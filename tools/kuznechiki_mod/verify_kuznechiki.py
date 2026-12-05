"""Post-install round-trip verifier for Anchorage Kuznechiki (Arizona tid=22) mod."""

from __future__ import annotations

import os
import struct
import sys

import numpy as np
import pyswizzle
from PIL import Image

MOD_DIR = os.path.dirname(os.path.abspath(__file__))
TOOLS_DIR = os.path.dirname(MOD_DIR)
ROOT_DIR = os.path.dirname(TOOLS_DIR)
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from frostbite_tex import decode_texture_rgba, open_and_unpack, resolve_asset_textures, unpack_kraken_chunk
from headshot_manager import (
    _t3db_mpeg2_crc32,
    decompress_chunk185,
    resolve_cas_path,
    resolve_chunk185_location,
)
from install_kuznechiki import (
    UI_T22_SUBPATHS,
    _active_globals_toc,
    _collect_t22_slots,
    _locate_pkg02_cas01,
    _parse_t3db_layout,
    _read_field,
)
from kit_manager import ARIZONA_ARENA_DEFS, scan_all_kit_slots
from logos_manager import decode_bc3_linear
from savedata_sync import _extract_lz4_t3db, find_t3db_saves


def verify_all(root_dir: str = ROOT_DIR, preview_dir: str | None = None) -> None:
    if preview_dir:
        os.makedirs(preview_dir, exist_ok=True)

    # 1. Verify UI t22 logos (all unique paths + slots unpack cleanly, non-empty RGBA)
    cas02 = _locate_pkg02_cas01(root_dir)
    buf02 = open(cas02, "rb").read()
    t22_slots = _collect_t22_slots(buf02)
    assert len(t22_slots) >= 20, f"Expected >=20 t22 slots, got {len(t22_slots)}"
    assert {s["sub"] for s in t22_slots} == set(UI_T22_SUBPATHS), "Missing t22 subpaths"
    for s in t22_slots:
        raw, _blks = unpack_kraken_chunk(buf02, s["tex_off"], s["total_sz"])
        sw = ((s["w"] + 31) // 32) * 32
        sh = ((s["h"] + 31) // 32) * 32
        assert len(raw) == sw * sh, f"{s['sub']}: unpacked {len(raw)} != {sw*sh}"
        lin = pyswizzle.ps4_deswizzle(raw, (sw, sh), (4, 4), 16)
        im = decode_bc3_linear(lin, sw, sh).crop((0, 0, s["w"], s["h"]))
        assert np.array(im)[..., 3].max() == 255, f"{s['sub']} empty alpha!"
        if preview_dir and s["sub"] in ("largestylized/left", "largestylized/right", "large", "extralargemono", "hutcardfreeagency"):
            im.save(os.path.join(preview_dir, f"ui_{s['sub'].replace('/', '_')}.png"))
    print(f"[OK] UI t22 slots: {len(t22_slots)}/20 round-trip decoded & verified")

    # 2. Verify Ice Logos (pkg05)
    g05 = os.path.join("superbundlelayout", "nhl_installpackage_05", "cas_01.cas")
    ice_checked = 0
    for ap in (
        "content/common/logo/arizona/logo_arizona_color",
        "content/common/logo/arizona/logo_arizona_normal",
        "content/common/logo/arizona2/logo_arizona2_color",
        "content/common/logo/arizona3/logo_arizona3_color",
    ):
        slots = resolve_asset_textures(ap, g05, "contentsb.toc", root_dir=root_dir, group_idx=0)
        for i, sl in enumerate(slots):
            assert sl["orig_full_off"] < 0x40000000, f"Ice slot >1 GiB: {ap}[{i}] off={sl['orig_full_off']}"
            raw = open_and_unpack(sl)
            im = decode_texture_rgba(raw, sl["w"], sl["h"], sl["fmt"])
            ice_checked += 1
            if preview_dir and ap.endswith("logo_arizona_color") and sl["orig_full_sz"] > 100:
                im.resize((512, 512)).save(os.path.join(preview_dir, f"ice_az1_slot{i}.png"))
            elif preview_dir and ap.endswith("logo_arizona_normal"):
                im.resize((512, 512)).save(os.path.join(preview_dir, "ice_az1_normal.png"))
    print(f"[OK] Ice logo bundles: {ice_checked} slots unpacked & verified")

    # 3. Verify Chunk 185 T3DB tables + CRC32
    toc_p = _active_globals_toc(root_dir)
    is_patch, cas_idx, offset, size = resolve_chunk185_location(toc_p)
    cas_p = resolve_cas_path(is_patch, cas_idx, root_dir=root_dir)
    chunk = decompress_chunk185(cas_p, offset, size)
    bounds, fmaps, schema_rlow = _parse_t3db_layout(chunk)
    for tn in ("kOtt", "StEO", "vzos", "xjgw", "hHbv", "TPhA"):
        toff, tend = bounds[tn]
        stored = struct.unpack_from("<I", chunk, tend)[0]
        calc = _t3db_mpeg2_crc32(chunk[toff + 40:tend])
        assert stored == calc, f"{tn} CRC mismatch {stored:#x} != {calc:#x}"

    def _get_rows(tn: str, pred) -> list[dict]:
        toff, _ = bounds[tn]
        hdr = struct.unpack_from("<10I", chunk, toff)
        rsz, cre, nf = hdr[2], (hdr[5] >> 16) & 0xFFFF, hdr[7]
        rbase = toff + 40 + nf * 16
        fm = fmaps[tn]
        rows = []
        for ri in range(cre):
            rec = chunk[rbase + ri * rsz:rbase + (ri + 1) * rsz]
            v = int.from_bytes(rec, "little")
            d = {k: _read_field(rec, v, fi) for k, fi in fm.items()}
            if pred(d):
                rows.append(d)
        return rows

    k = _get_rows("kOtt", lambda d: d["vfEq"] == 22)[0]
    assert k["AUsv"] == "Anchorage Kuznechiki" and k["bhQD"] == "Anchorage"
    assert k["cXHn"] == "Kuznechiki"
    assert k["xsnn"] == "KZK" and k["rbPR"] == "PHX" and k["CsxT"] == 64

    s = _get_rows("StEO", lambda d: d["vfEq"] == 22)[0]
    assert s["bAFc"] == "Kuznechiki Arena" and s["bhQD"] == "Anchorage, AK"

    donor_audio = _get_rows("kOtt", lambda d: d["vfEq"] == 31)[0]
    donor_arena = _get_rows("StEO", lambda d: d["vfEq"] == 31)[0]
    donor_mascot = _get_rows("kOtt", lambda d: d["vfEq"] == 9)[0]
    assert k["psTs"] == donor_audio["psTs"]
    assert s["KRxJ"] == donor_arena["KRxJ"] and s["ouSN"] == donor_arena["ouSN"]
    assert s["hDRl"] == 22
    for field in ("NKvt", "Jdyj", "KYOi", "QHqO", "IwDk"):
        assert k[field] == donor_mascot[field], field
    if "KRxJ" in k:
        assert k["KRxJ"] == donor_audio["KRxJ"]

    xj = _get_rows("xjgw", lambda d: d["mCXg"] == 22)
    active_xj = [(r["cVLR"], r["FccT"]) for r in xj if r["kKYN"] == 1]
    assert sorted(active_xj) == [(1, 0), (1, 1)], f"Unexpected active kits: {active_xj}"

    tp = _get_rows("TPhA", lambda d: d["mCXg"] == 22 and d["wDKB"] >= 2014)[0]
    assert tp["AUsv"] in ("Anchorage Kuznechiki", "$NHLTeamName_PHX"), f"Unexpected TPhA.AUsv: {tp['AUsv']!r}"
    assert tp["xsnn"] in ("KZK", "$NHLTeamName_Abbr3_PHX"), f"Unexpected TPhA.xsnn: {tp['xsnn']!r}"
    print("[OK] Chunk 185: 6/6 T3DB CRC32 valid, kOtt/StEO/vzos/xjgw/hHbv/TPhA verified")

    # 3b. Verify savedata T3DB files
    sv_cnt = 0
    for sv in find_t3db_saves(root_dir):
        parsed = _extract_lz4_t3db(open(sv["path"], "rb").read(), sv["path"])
        if not parsed:
            continue
        _lz_off, dec = parsed
        sb, sf, _ = _parse_t3db_layout(bytes(dec), fallback_rlow=schema_rlow)
        for tn in ("kOtt", "StEO", "xjgw", "hHbv"):
            if tn in sb:
                toff, tend = sb[tn]
                assert struct.unpack_from("<I", dec, tend)[0] == _t3db_mpeg2_crc32(dec[toff + 40:tend]), f"{sv['folder']} {tn} CRC mismatch"
        if "kOtt" in sb:
            toff, _ = sb["kOtt"]
            hdr = struct.unpack_from("<10I", dec, toff)
            rsz, cre, nf = hdr[2], (hdr[5] >> 16) & 0xFFFF, hdr[7]
            rbase = toff + 40 + nf * 16
            fm = sf["kOtt"]
            sv_kott = {}
            for ri in range(cre):
                rec = bytes(dec[rbase + ri * rsz:rbase + (ri + 1) * rsz])
                v = int.from_bytes(rec, "little")
                tid = _read_field(rec, v, fm["vfEq"])
                if tid in (9, 22, 31):
                    sv_kott[tid] = {fn: _read_field(rec, v, fdef) for fn, fdef in fm.items()}
            if 22 in sv_kott:
                k22 = sv_kott[22]
                assert k22["AUsv"] == "Anchorage Kuznechiki"
                assert k22["rbPR"] == "PHX", f"{sv['folder']} kOtt.rbPR={k22['rbPR']!r}"
                assert k22["XooE"] == 0x0B8F59
                if 31 in sv_kott:
                    assert k22["psTs"] == sv_kott[31]["psTs"], f"{sv['folder']} psTs mismatch"
                if 9 in sv_kott:
                    for field in ("NKvt", "Jdyj", "KYOi", "QHqO", "IwDk"):
                        assert k22[field] == sv_kott[9][field], f"{sv['folder']} mascot {field} mismatch"
        if "StEO" in sb:
            toff, _ = sb["StEO"]
            hdr = struct.unpack_from("<10I", dec, toff)
            rsz, cre, nf = hdr[2], (hdr[5] >> 16) & 0xFFFF, hdr[7]
            rbase = toff + 40 + nf * 16
            fm = sf["StEO"]
            sv_steo = {}
            for ri in range(cre):
                rec = bytes(dec[rbase + ri * rsz:rbase + (ri + 1) * rsz])
                v = int.from_bytes(rec, "little")
                tid = _read_field(rec, v, fm["vfEq"])
                if tid in (22, 31):
                    sv_steo[tid] = {fn: _read_field(rec, v, fdef) for fn, fdef in fm.items()}
            if 22 in sv_steo:
                s22 = sv_steo[22]
                assert s22["hDRl"] == 22, f"{sv['folder']} StEO.hDRl={s22['hDRl']}"
                if 31 in sv_steo:
                    assert s22["KRxJ"] == sv_steo[31]["KRxJ"], f"{sv['folder']} StEO.KRxJ mismatch"
                    assert s22["ouSN"] == sv_steo[31]["ouSN"], f"{sv['folder']} StEO.ouSN mismatch"
        sv_cnt += 1
    print(f"[OK] Savedata T3DB: {sv_cnt} saves verified (team 22 + Seattle audio + Dallas mascot)")

    # 4. Verify Arena & Kits
    for adef in ARIZONA_ARENA_DEFS:
        slots = resolve_asset_textures(adef["asset"], adef["g_cas"], adef["g_toc"], root_dir=root_dir, group_idx=adef["group_idx"])
        for sl in slots:
            if sl["role"] in adef["roles"]:
                assert sl["orig_full_off"] < 0x40000000, f"Arena slot >1 GiB: {adef['key']} off={sl['orig_full_off']}"
                im = decode_texture_rgba(open_and_unpack(sl), sl["w"], sl["h"], sl["fmt"])
                if preview_dir and sl["role"] == "color" and adef["key"] in ("banner_roof", "scoreboard", "entrance_logo"):
                    im.save(os.path.join(preview_dir, f"arena_rt_{adef['key']}.png"))
    kslots = scan_all_kit_slots(root_dir=root_dir)
    for key in ("home_jersey_normal", "away_jersey_normal", "away_helm_color"):
        sl = kslots[key]
        im = decode_texture_rgba(open_and_unpack(sl), sl["w"], sl["h"], sl["fmt"])
        if preview_dir:
            im.save(os.path.join(preview_dir, f"kit_rt_{key}.png"))
    print(f"[OK] Arena ({len(ARIZONA_ARENA_DEFS)} assets) & Kits verified cleanly")

    # 5. Verify Russian localization Chunk 90 (legacy eboot HUD hooks are intentionally disabled)
    import patch_localization as pl
    pl.ROOT = pl.Path(root_dir)
    pl.TOC = pl.ROOT / "game-UPDATE/Patch/Gen4b/globals.toc"
    pl.CAS = pl.ROOT / "game-UPDATE/Patch/Gen4b/superbundlelayout/nhl_installpackage_00/cas_02.cas"
    _, _, _, _, _, _, loc_changes, _ = pl.build()
    assert not loc_changes, f"Russian localization Chunk 90 missing keys: {loc_changes}"
    print("[OK] Chunk 90 (rus_ru.db): all 17 Anchorage Kuznechiki / KZK localization keys verified")

    # 6. Verify 20 Kuznechiki 4-5 year NHL contracts in Chunk 185 & saves
    import apply_kuznechiki_contracts as akc
    c185_pending = akc.patch_contracts_in_t3db(bytearray(chunk), verify_crc=True)
    assert not c185_pending, f"Chunk 185 contracts out of sync: {len(c185_pending)} pending"
    sv_contracts_ok = 0
    for sv in find_t3db_saves(root_dir):
        parsed = _extract_lz4_t3db(open(sv["path"], "rb").read(), sv["path"])
        if not parsed:
            continue
        sp = akc.patch_contracts_in_t3db(bytearray(parsed[1]), verify_crc=True)
        assert not sp, f"Save {sv['folder']} contracts out of sync: {len(sp)} pending"
        sv_contracts_ok += 1
    print(f"[OK] Kuznechiki contracts: 20/20 players on 4-5yr NHL deals verified in Chunk 185 + {sv_contracts_ok} saves")


if __name__ == "__main__":
    out_dir = sys.argv[1] if len(sys.argv) > 1 else None
    verify_all(ROOT_DIR, out_dir)
