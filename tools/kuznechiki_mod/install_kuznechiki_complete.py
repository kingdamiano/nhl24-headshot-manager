"""All-in-one complete installer for the Anchorage Kuznechiki mod (NHL 24 PC).

Installs the ENTIRE Anchorage Kuznechiki package on top of a clean or modded NHL 24 PC
installation in one command (with automatic timestamped backups before every stage):

  Stage 1: Core club mod (`install_kuznechiki_full.py`)
           - UI logos (21 slots for team 22)
           - Ice logos (center ice KUZNECHIKI ARENA)
           - Arena visuals (13 slots)
           - T3DB club tables + Seattle Kraken arena audio + Dallas Stars mascot (Victor E. Green)
           - Russian localization Chunk 90 (rus_ru.db, 17 keys; eboot.bin untouched)
           - RBK Home & Away uniforms (round-patch KZK jerseys, pants, socks, fonts, relief cleanup)
  Stage 2: Extended Arena, Crowd & Ice Projection (`install_kuznechiki_arena_crowd_extra.py`)
           - `powerring`: 11 Base+Patch LED banners & scoreboard (with TextureResource mip1/mip2 sync)
           - `arena_extra`: tarp & painted scoreboard
           - `crowd`: all 43/43 crowd/chair/trainer/flag/sign/head textures in-place
                      with TextureResource mip1/mip2 sync (Pause-Menu-safe!)
           - `ice_projection`: 2000x850 VP80 WebM on-ice intro projection
  Stage 3: 20 Custom Players — 3D Gamefaces & Jersey Portraits (`install_20_faces_and_portraits.py`)
           - 20 custom 3D gameface UV textures (`male_60077..male_60195`)
           - 20 custom 512x352 portraits in Kuznechiki jerseys (`p6152..p25193`)
  Stage 4: 20-Player Calibrated Roster, Lineups & 4-5 Year Contracts
           - `apply_kuznechiki_roster_and_lineups.py` (stats, X-Factors, eGlu lineups)
           - `apply_kuznechiki_contracts.py` (4-5 year NHL contracts, $69.00M 20-man cap)
  Stage 5: Post-install verification (`verify_kuznechiki.py`)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

MOD_DIR = Path(__file__).resolve().parent
TOOLS_DIR = MOD_DIR.parent
DEFAULT_ROOT = TOOLS_DIR.parent

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
if str(MOD_DIR) not in sys.path:
    sys.path.insert(0, str(MOD_DIR))


def _run_step(title: str, cmd: list[str], cwd: Path) -> None:
    print(f"\n=== {title} ===", flush=True)
    res = subprocess.run(cmd, cwd=str(cwd))
    if res.returncode != 0:
        raise RuntimeError(f"Step failed ({res.returncode}): {' '.join(cmd)}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="One-command complete installer for the Anchorage Kuznechiki NHL 24 mod."
    )
    parser.add_argument("--game-dir", default=str(DEFAULT_ROOT), help="Path to NHL24PC root folder")
    parser.add_argument("--dry-run", action="store_true", help="Validate all assets and plans without writing files")
    parser.add_argument("--skip-core", action="store_true", help="Skip Stage 1 (core club mod)")
    parser.add_argument("--skip-extended", action="store_true", help="Skip Stage 2 (powerring/arena_extra/crowd/projection)")
    parser.add_argument("--skip-faces", action="store_true", help="Skip Stage 3 (20 3D gamefaces & 20 jersey portraits)")
    parser.add_argument("--skip-roster", action="store_true", help="Skip Stage 4 (roster, eGlu lineups & 4-5yr contracts)")
    parser.add_argument("--skip-verify", action="store_true", help="Skip Stage 5 (final verify_kuznechiki.py)")
    args = parser.parse_args()

    game_dir = Path(args.game_dir).resolve()
    py = sys.executable

    if not args.dry_run:
        from kuznechiki_uniform_editor import ensure_game_closed
        ensure_game_closed()

    print(f"Anchorage Kuznechiki Complete Installer | game_dir={game_dir} | dry_run={args.dry_run}", flush=True)

    # Stage 1: Core club mod
    if not args.skip_core:
        cmd = [py, "-u", str(MOD_DIR / "install_kuznechiki_full.py"), "--game-dir", str(game_dir)]
        if args.dry_run:
            cmd.append("--dry-run")
        _run_step("1/5: Core club mod (logos, ice, arena, DB, audio/mascot, rus_ru.db, RBK uniforms)", cmd, game_dir)

    # Stage 2: Extended arena, crowd & projection (one safe backed-up stage at a time)
    if not args.skip_extended:
        for sub_idx, stage in enumerate(("powerring", "arena_extra", "crowd", "ice_projection"), 1):
            cmd = [
                py, "-u", str(MOD_DIR / "install_kuznechiki_arena_crowd_extra.py"),
                "--game-dir", str(game_dir),
                "--only", stage,
            ]
            if args.dry_run:
                cmd.append("--dry-run")
            _run_step(f"2.{sub_idx}/5: Extended pack — {stage}", cmd, game_dir)

    # Stage 3: 20 custom 3D gamefaces & 20 jersey portraits
    if not args.skip_faces:
        cmd = [
            py, "-u", str(MOD_DIR / "install_20_faces_and_portraits.py"),
            "--game-dir", str(game_dir),
            "--tools-dir", str(TOOLS_DIR),
        ]
        if args.dry_run:
            cmd.append("--dry-run")
        _run_step("3/5: 20 custom 3D gamefaces & 20 jersey portraits", cmd, game_dir)

    # Stage 4: 20-player calibrated roster, eGlu lineups & 4-5 year contracts
    if not args.skip_roster:
        cmd = [py, "-u", str(MOD_DIR / "apply_kuznechiki_roster_and_lineups.py"), "--game-dir", str(game_dir)]
        if args.dry_run:
            cmd.append("--dry-run")
        _run_step("4/5: 20-player calibrated roster, lineups & 4-5 year contracts", cmd, game_dir)
        if args.dry_run:
            _run_step(
                "4b/5: 4-5 year NHL contracts dry-run",
                [py, "-u", str(MOD_DIR / "apply_kuznechiki_contracts.py"), "--game-dir", str(game_dir), "--dry-run"],
                game_dir,
            )

    # Stage 5: Post-install verification
    if not args.skip_verify and not args.dry_run:
        _run_step("5/5: Final post-install verification", [py, "-u", str(MOD_DIR / "verify_kuznechiki.py")], game_dir)

    print("\n============================================================")
    if args.dry_run:
        print("[OK] DRY-RUN PASSED CLEANLY FOR ALL STAGES.")
    else:
        print("[OK] ANCHORAGE KUZNECHIKI COMPLETE MOD INSTALLED & VERIFIED!")
        print("     Мод полностью установлен (клуб, форма, арена, трибуны 43/43,")
        print("     проекция льда, маскот Victor E. Green, звук Seattle Kraken,")
        print("     20 3D-лиц, 20 портретов в джерси, состав и контракты 4-5 лет).")
    print("============================================================", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
