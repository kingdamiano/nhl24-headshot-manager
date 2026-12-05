"""Apply 4-5 year long-term NHL contracts for all 20 Anchorage Kuznechiki players
in active Chunk 185 and all active T3DB saves (RosterCustom0, RosterCustom1, etc.).

Verified against NHL 24 T3DB <database> XML schema (`ubPc` / exhibitionplayerbiotable):
  - IhDG (contractlength, rangelow=0)       : 4 or 5 years
  - kKhd (contractdollars, rangelow=0)      : AAV / $5,000 (total 20-man cap = $69.00M)
  - tmHg (contractismultiyear, rangelow=0)  : 1
  - GowQ (contractstatus, rangelow=-1)      : logical 0 (raw 1 = signed NHL contract)
  - LoVD (contractis2way, rangelow=0)       : 0 (1-way NHL contract)
  - tUvy (contractneedsentrylevel, rangelow=0): 0
  - KlrI / vRzI / Jodx (extension fields)   : 0
  - dXSB (team, rangelow=-1)                : logical 22 (raw 23 = Anchorage Kuznechiki)
  - dbBW (proteam, rangelow=-1)             : logical 22 (raw 23 = Anchorage Kuznechiki)
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
import uuid
from datetime import datetime
from pathlib import Path

MOD_DIR = Path(__file__).resolve().parent
TOOLS_DIR = MOD_DIR.parent
DEFAULT_ROOT = TOOLS_DIR.parent

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
if str(MOD_DIR) not in sys.path:
    sys.path.insert(0, str(MOD_DIR))

import headshot_manager as hm
import install_kuznechiki as ik
import kuznechiki_uniform_editor as kue
import savedata_sync as ss
from presentation_savedata import prepare_save_replacement

# (pid): (display_name, years, aav_dollars)
# 10 core players (OVR 80-87) on 5-year deals; 10 depth players (OVR 72-79) on 4-year deals.
# Total 20-player cap hit = $69.00M (cleanly inside NHL 24 cap floor $61.7M .. ceiling $83.5M).
KUZNECHIKI_CONTRACTS: dict[int, tuple[str, int, int]] = {
    21073: ("Demian Osas",          5, 7_500_000),  # 87 OVR C
    17120: ("Alexey Hvesko",        5, 6_750_000),  # 86 OVR LW
    22876: ("Yulian Rudenko",       5, 6_250_000),  # 85 OVR C
    7336:  ("Sasha Hvesko",         5, 5_500_000),  # 84 OVR RW
    7726:  ("Andrew Malyshev",      5, 5_500_000),  # 84 OVR LD
    11932: ("Andrew Babich",        5, 5_500_000),  # 84 OVR G
    21310: ("Egor Popov",           5, 4_750_000),  # 83 OVR LD
    8840:  ("Danil Yakimov",        5, 4_250_000),  # 82 OVR RW
    9742:  ("Nazar Seleznev",       5, 3_250_000),  # 80 OVR LW
    14861: ("Denis Malik",          5, 3_250_000),  # 80 OVR LD
    6152:  ("Osahenrumwen Zarba",   4, 2_500_000),  # 79 OVR LD
    14857: ("Vladislav Slavenskiy", 4, 2_500_000),  # 79 OVR LD
    9317:  ("Mikhail Timoshin",     4, 2_000_000),  # 78 OVR C
    15501: ("Eghenariore Zarba",    4, 2_000_000),  # 78 OVR LD
    6611:  ("Vladimir Kassin",      4, 1_500_000),  # 77 OVR LW
    13157: ("Sasha Babich",         4, 1_500_000),  # 77 OVR G
    21060: ("Sergey Skomskiy",      4, 1_500_000),  # 77 OVR RW
    25193: ("Egor Gulik",           4, 1_150_000),  # 75 OVR C
    20072: ("Roman Kartashev",      4,   950_000),  # 73 OVR LW
    6187:  ("Danya Berezyuk",       4,   900_000),  # 72 OVR RW
}

_UBPC_RLOW = {
    "dXSB": -1,
    "dbBW": -1,
    "GowQ": -1,
    "IhDG": 0,
    "kKhd": 0,
    "tmHg": 0,
    "LoVD": 0,
    "tUvy": 0,
    "KlrI": 0,
    "vRzI": 0,
    "Jodx": 0,
}


def patch_contracts_in_t3db(buf: bytearray, verify_crc: bool = True) -> list[dict]:
    """Patch ubPc contract fields for all 20 Kuznechiki players and recalculate ubPc CRC32."""
    db_off = buf.find(b"DB\x00\x08")
    if db_off < 0:
        raise RuntimeError("T3DB magic DB\\x00\\x08 not found")
    n_t = struct.unpack_from("<I", buf, db_off + 16)[0]
    d_end = db_off + 24 + n_t * 8
    tl = sorted(
        (
            d_end + struct.unpack_from("<I", buf, db_off + 24 + i * 8 + 4)[0],
            bytes(buf[db_off + 24 + i * 8 : db_off + 28 + i * 8]).decode("latin-1"),
        )
        for i in range(n_t)
    )
    ui = next(k for k, (_, tn) in enumerate(tl) if tn == "ubPc")
    toff = tl[ui][0]
    if ui + 1 < len(tl):
        tend = tl[ui + 1][0]
    else:
        hdr_last = struct.unpack_from("<10I", buf, toff)
        tend = toff + 40 + hdr_last[7] * 16 + (hdr_last[5] & 0xFFFF) * hdr_last[2]

    stored_crc = struct.unpack_from("<I", buf, tend)[0]
    calc_crc = hm._t3db_mpeg2_crc32(bytes(buf[toff + 40 : tend]))
    if verify_crc and stored_crc != calc_crc:
        raise RuntimeError(f"ubPc input CRC mismatch: stored={stored_crc:#x} != calc={calc_crc:#x}")

    hdr = struct.unpack_from("<10I", buf, toff)
    rsz, cre, nf = hdr[2], (hdr[5] >> 16) & 0xFFFF, hdr[7]
    dbase = toff + 40
    rbase = dbase + nf * 16
    fmap: dict[str, tuple[int, int, int]] = {}
    for fi in range(nf):
        ft_t, bo, nm, bd = struct.unpack_from("<II4sI", buf, dbase + fi * 16)
        fmap[nm.decode("latin-1")] = (ft_t, bo, bd)

    _, pid_bo, pid_bd = fmap["oazN"]
    pid_mask = (1 << pid_bd) - 1

    changes: list[dict] = []
    seen_pids: set[int] = set()
    for ri in range(cre):
        pos = rbase + ri * rsz
        rec = bytes(buf[pos : pos + rsz])
        v = int.from_bytes(rec, "little")
        pid = (v >> pid_bo) & pid_mask
        if pid not in KUZNECHIKI_CONTRACTS:
            continue
        seen_pids.add(pid)
        name, yrs, aav = KUZNECHIKI_CONTRACTS[pid]
        if aav % 5000 != 0:
            raise ValueError(f"AAV must be multiple of $5,000: {aav}")
        desired = {
            "dXSB": 22,          # Anchorage Kuznechiki (raw 23)
            "dbBW": 22,          # Pro team Anchorage Kuznechiki (raw 23)
            "GowQ": 0,           # Signed NHL contract (raw 1)
            "IhDG": yrs,         # 4 or 5 years
            "kKhd": aav // 5000, # Contract AAV / $5,000
            "tmHg": 1,           # Multi-year
            "LoVD": 0,           # 1-way NHL contract
            "tUvy": 0,           # Not ELC required
            "KlrI": 0,
            "vRzI": 0,
            "Jodx": 0,
        }
        row_diff = {}
        new_v = v
        for fn, logical_val in desired.items():
            _, bo, bd = fmap[fn]
            mask = (1 << bd) - 1
            raw_old = (v >> bo) & mask
            raw_new = logical_val - _UBPC_RLOW[fn]
            if not (0 <= raw_new <= mask):
                raise ValueError(f"Field {fn} out of range: {raw_new}")
            if raw_old != raw_new:
                row_diff[fn] = (raw_old + _UBPC_RLOW[fn], logical_val)
                new_v = (new_v & ~(mask << bo)) | (raw_new << bo)
        if row_diff:
            buf[pos : pos + rsz] = new_v.to_bytes(rsz, "little")
            changes.append({"pid": pid, "name": name, "years": yrs, "aav": aav, "diff": row_diff})

    if len(seen_pids) != len(KUZNECHIKI_CONTRACTS):
        missing = sorted(set(KUZNECHIKI_CONTRACTS) - seen_pids)
        raise RuntimeError(f"Missing Kuznechiki PIDs in ubPc: {missing}")

    if changes:
        new_crc = hm._t3db_mpeg2_crc32(bytes(buf[toff + 40 : tend]))
        struct.pack_into("<I", buf, tend, new_crc)
    return changes


def apply_contracts(root_dir: Path, dry_run: bool = False) -> dict[str, int]:
    root_str = str(root_dir)
    if not dry_run:
        kue.ensure_game_closed()

    toc_p = Path(ik._active_globals_toc(root_str))
    is_p, cas_idx, off, sz = hm.resolve_chunk185_location(str(toc_p))
    cas_p = Path(hm.resolve_cas_path(is_p, cas_idx, root_dir=root_str))

    c185_orig = hm.decompress_chunk185(str(cas_p), off, sz)
    c185_buf = bytearray(c185_orig)
    c185_changes = patch_contracts_in_t3db(c185_buf, verify_crc=True)
    if patch_contracts_in_t3db(bytearray(c185_buf), verify_crc=True):
        raise RuntimeError("Chunk 185 contract patch is not idempotent")

    total_cap = sum(aav for _, _, aav in KUZNECHIKI_CONTRACTS.values())
    print(f"[Chunk 185] {cas_p.name}@{off}: {len(c185_changes)} players updated (20-man cap=${total_cap/1e6:.2f}M)")

    saves_plan = []
    for sv in ss.find_t3db_saves(root_str):
        sp = Path(sv["path"])
        raw = sp.read_bytes()
        parsed = ss._extract_lz4_t3db(raw, str(sp))
        if not parsed:
            continue
        _, dec = parsed
        sbuf = bytearray(dec)
        sch = patch_contracts_in_t3db(sbuf, verify_crc=True)
        if patch_contracts_in_t3db(bytearray(sbuf), verify_crc=True):
            raise RuntimeError(f"Save {sv['folder']} contract patch is not idempotent")
        out_d, out_i = prepare_save_replacement(raw, str(sp), sbuf)
        print(f"[Save {sv['folder']}] {len(sch)} players updated | DATA {len(raw)}->{len(out_d)}B")
        saves_plan.append((sv["folder"], sp, raw, sch, out_d, out_i))

    if dry_run:
        for pid, (name, yrs, aav) in sorted(KUZNECHIKI_CONTRACTS.items(), key=lambda x: (-x[1][2], x[1][0])):
            print(f"  pid={pid:5d} {name:22s} {yrs} yrs x ${aav/1e6:4.2f}M")
        return {"chunk185": len(c185_changes), "saves": len(saves_plan)}

    bak_dir = (
        root_dir
        / "user/mods_backup/kuznechiki_mod"
        / ("part3_contracts_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
    )
    bak_dir.mkdir(parents=True, exist_ok=False)

    if c185_changes:
        shutil.copy2(toc_p, bak_dir / toc_p.name)
        shutil.copy2(cas_p, bak_dir / cas_p.name)
        hm._pack_and_write_chunk185(c185_buf, str(cas_p), cas_idx, off, sz, str(toc_p), str(bak_dir / "chunk185_before.bin"))
        is_p2, cas_idx2, off2, sz2 = hm.resolve_chunk185_location(str(toc_p))
        rb = hm.decompress_chunk185(hm.resolve_cas_path(is_p2, cas_idx2, root_dir=root_str), off2, sz2)
        if rb != bytes(c185_buf):
            raise RuntimeError("Chunk 185 readback mismatch after contract patch")
        print(f"[OK] Chunk 185 contracts written & verified ({off2}, {sz2}B)")

    saved_cnt = 0
    for folder, sp, raw, sch, out_d, out_i in saves_plan:
        if not sch:
            print(f"[OK] Save {folder} contracts already up to date")
            continue
        idx_p = sp.with_name("INDEX")
        s_bak = bak_dir / "saves" / folder
        s_bak.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sp, s_bak / "DATA")
        old_idx = idx_p.read_bytes() if idx_p.exists() else None
        if old_idx is not None:
            shutil.copy2(idx_p, s_bak / "INDEX")
        try:
            sp.write_bytes(out_d)
            if out_i is not None:
                idx_p.write_bytes(out_i)
            rb_parsed = ss._extract_lz4_t3db(sp.read_bytes(), str(sp))
            if not rb_parsed or patch_contracts_in_t3db(bytearray(rb_parsed[1]), verify_crc=True):
                raise RuntimeError(f"Save {folder} readback verification failed")
        except Exception:
            sp.write_bytes(raw)
            if old_idx is not None:
                idx_p.write_bytes(old_idx)
            raise
        saved_cnt += 1
        print(f"[OK] Save {folder} contracts written & verified")

    print(f"FULL BACKUP: {bak_dir}")
    return {"chunk185": len(c185_changes), "saves": saved_cnt}


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply 4-5 year contracts to all 20 Anchorage Kuznechiki players.")
    parser.add_argument("--game-dir", default=str(DEFAULT_ROOT))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    apply_contracts(Path(args.game_dir).resolve(), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
