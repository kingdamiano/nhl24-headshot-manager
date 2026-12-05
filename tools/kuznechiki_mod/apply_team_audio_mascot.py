"""Safely apply Seattle Kraken arena audio and Dallas Stars mascot (Victor E. Green)
to team 22 (Anchorage Kuznechiki) in active Chunk 185 and all active T3DB saves.

Preserves:
  - StEO.hDRl == 22 (custom green Kuznechiki arena visuals)
  - kOtt.rbPR == 'PHX' (active localization lookup key)
  - Chunk 90 (Russian localization rus_ru.db)
  - All other teams, players, gamefaces, portraits, and save sections
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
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
from team_audio_mascot import patch_audio_mascot


def apply_audio_mascot(root_dir: Path, dry_run: bool = False) -> None:
    root_str = str(root_dir)
    if not dry_run:
        kue.ensure_game_closed()

    toc_p = Path(ik._active_globals_toc(root_str))
    is_p, cas_idx, off, sz = hm.resolve_chunk185_location(str(toc_p))
    cas_p = Path(hm.resolve_cas_path(is_p, cas_idx, root_dir=root_str))

    c185_orig = hm.decompress_chunk185(str(cas_p), off, sz)
    c185_buf = bytearray(c185_orig)
    _, _, schema_rlow = ik._parse_t3db_layout(bytes(c185_orig))

    c185_changes = patch_audio_mascot(c185_buf, schema_rlow, verify_crc=True)
    # Confirm idempotency in memory
    if patch_audio_mascot(bytearray(c185_buf), schema_rlow, verify_crc=True):
        raise RuntimeError("Chunk 185 patch is not idempotent")

    print(f"[Chunk 185] {cas_p.name}@{off} ({sz}B): changes={[(c['table'], c['updates']) for c in c185_changes]}")

    saves_plan = []
    for sv in ss.find_t3db_saves(root_str):
        sp = Path(sv["path"])
        raw = sp.read_bytes()
        parsed = ss._extract_lz4_t3db(raw, str(sp))
        if not parsed:
            print(f"[Save {sv['folder']}] skipped (no LZ4 T3DB)")
            continue
        _, dec = parsed
        sbuf = bytearray(dec)
        sch = patch_audio_mascot(sbuf, schema_rlow, verify_crc=True)
        if patch_audio_mascot(bytearray(sbuf), schema_rlow, verify_crc=True):
            raise RuntimeError(f"Save {sv['folder']} patch is not idempotent")
        out_d, out_i = prepare_save_replacement(raw, str(sp), sbuf)
        print(
            f"[Save {sv['folder']}] changes={[(c['table'], c['updates']) for c in sch]} "
            f"| DATA {len(raw)}->{len(out_d)}B | INDEX={'rebuilt' if out_i is not None else 'none'}"
        )
        saves_plan.append((sv["folder"], sp, raw, sch, out_d, out_i))

    if dry_run:
        print("[dry-run] All Chunk 185 and save checks passed cleanly.")
        return

    # Create full timestamped backup folder (never overwriting existing backups)
    bak_dir = (
        root_dir
        / "user/mods_backup/kuznechiki_mod"
        / ("part3_audio_mascot_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
    )
    bak_dir.mkdir(parents=True, exist_ok=False)

    journal = {
        "root": root_str,
        "chunk185": {
            "toc": str(toc_p),
            "cas": str(cas_p),
            "old_off": off,
            "old_sz": sz,
            "changes": c185_changes,
        },
        "saves": [],
    }

    if c185_changes:
        shutil.copy2(toc_p, bak_dir / toc_p.name)
        shutil.copy2(cas_p, bak_dir / cas_p.name)
        bak_chunk = bak_dir / "chunk185_before.bin"
        hm._pack_and_write_chunk185(c185_buf, str(cas_p), cas_idx, off, sz, str(toc_p), str(bak_chunk))
        # Readback verification on Chunk 185
        is_p2, cas_idx2, off2, sz2 = hm.resolve_chunk185_location(str(toc_p))
        cas_p2 = Path(hm.resolve_cas_path(is_p2, cas_idx2, root_dir=root_str))
        rb = hm.decompress_chunk185(str(cas_p2), off2, sz2)
        if rb != bytes(c185_buf):
            raise RuntimeError("Chunk 185 readback mismatch after write!")
        journal["chunk185"]["new_off"] = off2
        journal["chunk185"]["new_sz"] = sz2
        print(f"[OK] Chunk 185 written & verified ({cas_p2.name}@{off2}, {sz2}B)")
    else:
        print("[OK] Chunk 185 already up to date")

    for folder, sp, raw, sch, out_d, out_i in saves_plan:
        if not sch:
            print(f"[OK] Save {folder} already up to date")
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
            # Readback verification on save
            rb_raw = sp.read_bytes()
            rb_parsed = ss._extract_lz4_t3db(rb_raw, str(sp))
            if not rb_parsed:
                raise RuntimeError(f"Save {folder} readback failed to extract LZ4 T3DB")
            rem = patch_audio_mascot(bytearray(rb_parsed[1]), schema_rlow, verify_crc=True)
            if rem:
                raise RuntimeError(f"Save {folder} still has pending audio/mascot edits after write: {rem}")
        except Exception:
            sp.write_bytes(raw)
            if old_idx is not None:
                idx_p.write_bytes(old_idx)
            raise
        journal["saves"].append({"folder": folder, "path": str(sp), "changes": sch})
        print(f"[OK] Save {folder} written & verified")

    (bak_dir / "journal.json").write_text(json.dumps(journal, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"FULL BACKUP: {bak_dir}")
    print("Seattle Kraken audio & Dallas Stars mascot (Victor E. Green) applied cleanly!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply Seattle Kraken audio & Dallas Stars mascot to team 22.")
    parser.add_argument("--game-dir", default=str(DEFAULT_ROOT))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    apply_audio_mascot(Path(args.game_dir).resolve(), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
