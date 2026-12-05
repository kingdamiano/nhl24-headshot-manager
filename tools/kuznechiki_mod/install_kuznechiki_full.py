"""One-command full installer for the Anchorage Kuznechiki club mod (NHL 24 PC).

Designed to be safely run on top of an existing modded NHL 24 installation
(preserving player gamefaces, portraits, face textures, and other teams).

Installs in order:
  1. UI logos (21 slots for team 22)
  2. Ice logos (center ice KUZNECHIKI ARENA + logo assets)
  3. Arena visuals (all 13 arena texture slots)
  4. T3DB club tables (teamid=22: name, city, colors, rbPR=PHX, xsnn=KZK,
     and RBK default uniform ordering via xjgw/UuZg) in Chunk 185 & active saves
  5. Russian localization (rus_ru.db Chunk 90 in game-UPDATE/Patch/Gen4b/globals.toc)
  6. Main RBK Home & Away uniforms (jerseys, pants, socks) via GUID-resolved
     kuznechiki_uniform_editor.install (updating both base & patch contentsb.toc
     and streaming tail pointers)
  7. RBK Home & Away lettering/number atlases (Home: black with bronze outline;
     Away: bronze/gold with black outline)

Note: Does NOT touch eboot.bin (legacy HUD hooks are intentionally omitted).
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

MOD_DIR = Path(__file__).resolve().parent
TOOLS_DIR = MOD_DIR.parent
DEFAULT_ROOT = TOOLS_DIR.parent

sys.path.insert(0, str(TOOLS_DIR))
sys.path.insert(0, str(MOD_DIR))

import frostbite_tex as ft
import install_kuznechiki as ik
import kuznechiki_uniform_editor as kue
import patch_localization as pl


RBK_UNIFORM_ASSETS = [
    ("rbk/home", "jersey", MOD_DIR / "assets/jerseys/home_jersey_color.png"),
    ("rbk/away", "jersey", MOD_DIR / "assets/jerseys/away_jersey_color.png"),
    ("rbk/home", "pant", MOD_DIR / "assets/jerseys/home_pant_color.png"),
    ("rbk/away", "pant", MOD_DIR / "assets/jerseys/away_pant_color.png"),
    ("rbk/home", "sock", MOD_DIR / "assets/jerseys/home_sock_color.png"),
    ("rbk/away", "sock", MOD_DIR / "assets/jerseys/away_sock_color.png"),
]

RBK_FONT_SPECS = [
    (
        "home",
        (
            "content/character/skater/league/nhl/arizona/rbk/home/font_rbk_arizona_home_color",
            "superbundlelayout/nhl_installpackage_05/cas_05.cas",
            "contentsb.toc",
            "superbundlelayout/nhl_installpackage_05/cas_02.cas",
        ),
        (12, 15, 12),    # fill: matte black
        (174, 140, 77),  # outline: bronze
    ),
    (
        "away",
        (
            "content/character/skater/league/nhl/arizona/rbk/away/font_rbk_arizona_away_color",
            "superbundlelayout/nhl_installpackage_05/cas_05.cas",
            "contentsb.toc",
            "superbundlelayout/nhl_installpackage_05/cas_02.cas",
        ),
        (174, 140, 77),  # fill: bronze/gold
        (12, 15, 12),    # outline: matte black
    ),
]


def _recolor_rbk_font(im: Image.Image, fill: tuple[int, int, int], border: tuple[int, int, int]) -> Image.Image:
    """Apply thick crisp outline while preserving original glyph alpha channel."""
    arr = np.array(im.convert("RGBA"))
    alpha = im.getchannel("A")
    inner5 = np.array(alpha.filter(ImageFilter.MinFilter(15))) > 127
    inner6 = np.array(alpha.filter(ImageFilter.MinFilter(17))) > 127
    weight = (inner5.astype(float) * 8.0 + inner6.astype(float)) / 9.0
    arr[:, :, :3] = np.rint(
        np.array(border, dtype=float) + (np.array(fill, dtype=float) - np.array(border, dtype=float)) * weight[:, :, None]
    ).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def _configure_paths(root_dir: Path) -> None:
    kue.ROOT = root_dir
    kue.BACK = root_dir / "user/mods_backup/kuznechiki_uniform_editor"
    pl.ROOT = root_dir
    pl.TOC = root_dir / "game-UPDATE/Patch/Gen4b/globals.toc"
    pl.CAS = root_dir / "game-UPDATE/Patch/Gen4b/superbundlelayout/nhl_installpackage_00/cas_02.cas"
    pl.BACKUP = root_dir / "user/mods_backup/kuznechiki_mod/experiments/russian_team_labels"


def run_dry_check(root_dir: Path) -> None:
    print(f"[dry-run] Game root: {root_dir}")
    cfg = ik._load_config()
    if cfg.get("artabbr") != "PHX" or cfg.get("abbrname") != "KZK":
        raise RuntimeError(f"Unexpected team_config.json keys: abbrname={cfg.get('abbrname')!r}, artabbr={cfg.get('artabbr')!r}")
    print(f"[dry-run] team_config.json OK (teamname={cfg['teamname']!r}, abbrname={cfg['abbrname']!r}, artabbr={cfg['artabbr']!r})")

    # Check all PNG assets exist
    for kit_key, part, png in RBK_UNIFORM_ASSETS:
        if not png.exists():
            raise FileNotFoundError(f"Missing uniform asset: {png}")
    print(f"[dry-run] Uniform PNG assets OK ({len(RBK_UNIFORM_ASSETS)} files)")

    # Check localization build (read-only)
    _, _, _, _, _, _, changes, _ = pl.build()
    print(f"[dry-run] Localization rus_ru.db OK (pending key updates: {len(changes)})")

    # Check RBK uniform GUID resolution
    cat = kue.catalog()
    for kit_key, part, _ in RBK_UNIFORM_ASSETS:
        slot, targets = kue.resolve(cat[kit_key][part])
        print(f"[dry-run] Resolved {kit_key}/{part}: {slot['w']}x{slot['h']} fmt={hex(slot['fmt'])}, targets={len(targets)}")

    # Check RBK font GUID resolution
    for side, spec, _, _ in RBK_FONT_SPECS:
        slot, targets = kue.resolve(spec)
        print(f"[dry-run] Resolved rbk/{side}/font: {slot['w']}x{slot['h']} fmt={hex(slot['fmt'])}, targets={len(targets)}")

    print("[dry-run] ALL CHECKS PASSED.")


def run_install(root_dir: Path) -> None:
    kue.ensure_game_closed()
    root_str = str(root_dir)

    print("[1/7] Installing UI logos (team 22)...")
    print(f"      -> {ik.install_ui_logos(root_str)} slots")

    print("[2/7] Installing ice logos (center ice KUZNECHIKI ARENA)...")
    print(f"      -> {ik.install_ice_logos(root_str)} slots")

    print("[3/7] Installing arena visuals (13 slots)...")
    print(f"      -> {ik.install_arena(root_str)} slots")

    print("[4/7] Patching T3DB club tables (team 22 name/colors/rbPR=PHX/RBK order/Seattle audio/Dallas mascot)...")
    print(f"      -> {ik.install_db(root_str)}")

    print("[5/7] Patching Russian localization (rus_ru.db Chunk 90)...")
    toc, rec, cas_id, old_off, old_size, packed, changes, _ = pl.build()
    if changes:
        pl.BACKUP.mkdir(parents=True, exist_ok=True)
        if not (pl.BACKUP / "globals.toc").exists():
            import json
            import shutil
            shutil.copy2(pl.TOC, pl.BACKUP / "globals.toc")
            with pl.CAS.open("rb") as f:
                f.seek(old_off)
                (pl.BACKUP / "rus_ru.chunk").write_bytes(f.read(old_size))
            (pl.BACKUP / "pointer.json").write_text(json.dumps({"offset": old_off, "size": old_size}), encoding="utf-8")
        with pl.CAS.open("ab") as f:
            new_off = f.tell()
            if new_off + len(packed) >= 0xFFFFFFFF:
                raise RuntimeError("CAS offset overflow for localization")
            f.write(packed)
            f.flush()
            os.fsync(f.fileno())
        updated = bytearray(toc)
        import struct
        struct.pack_into(">III", updated, rec, cas_id, new_off, len(packed))
        pl.TOC.write_bytes(updated)
        print(f"      -> updated {len(changes)} keys (off={new_off}, size={len(packed)})")
    else:
        print("      -> already up to date (0 pending keys)")

    print("[6/7] Installing RBK Home & Away uniforms (jerseys, pants, socks)...")
    cat = kue.catalog()
    for kit_key, part, png in RBK_UNIFORM_ASSETS:
        if not png.exists():
            raise FileNotFoundError(f"Missing uniform asset: {png}")
        bak = kue.install(cat[kit_key][part], str(png))
        print(f"      -> {kit_key}/{part} installed (rollback: {bak.name})")

    print("[7/8] Installing RBK Home & Away lettering/number atlases...")
    with tempfile.TemporaryDirectory() as tmp:
        for side, spec, fill, border in RBK_FONT_SPECS:
            slot, _ = kue.resolve(spec)
            raw = ft.open_and_unpack(slot)
            im = ft.decode_texture_rgba(raw, slot["w"], slot["h"], slot["fmt"])
            recolored = _recolor_rbk_font(im, fill, border)
            tmp_png = Path(tmp) / f"rbk_{side}_font.png"
            recolored.save(tmp_png)
            bak = kue.install(spec, str(tmp_png))
            print(f"      -> rbk/{side}/font installed (rollback: {bak.name})")

    print("[8/8] Cleaning legacy coyote relief (normal/coeff) on RBK Home & Away jerseys...")
    from kit_manager import auto_clean_jersey_relief

    j_bak = os.path.join(root_str, "user", "mods_backup", "kuznechiki_mod", "jerseys")
    os.makedirs(j_bak, exist_ok=True)
    for side in ("home", "away"):
        asset = f"content/character/skater/league/nhl/arizona/rbk/{side}/jersey_rbk_arizona_{side}_color"
        slots = ft.resolve_asset_textures(
            asset,
            os.path.join("superbundlelayout", "nhl_installpackage_05", "cas_05.cas"),
            "contentsb.toc",
            os.path.join("superbundlelayout", "nhl_installpackage_05", "cas_02.cas"),
            "contentsb.toc",
            root_dir=root_str,
        )
        for sl in slots:
            if sl["role"] in ("normal", "coeff"):
                orig = ft.decode_texture_rgba(ft.open_and_unpack(sl), sl["w"], sl["h"], sl["fmt"])
                cleaned = auto_clean_jersey_relief(orig, sl["role"])
                new_off, new_sz = ft.install_texture_slot(sl, cleaned.convert("RGBA"), j_bak)
                print(f"      -> rbk/{side} {sl['role']} cleaned (off={new_off}, sz={new_sz})")

    print("\nAnchorage Kuznechiki full installation complete! You can now launch NHL 24.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Full one-command Anchorage Kuznechiki mod installer.")
    parser.add_argument("--game-dir", type=str, default=str(DEFAULT_ROOT), help="Path to NHL24PC directory")
    parser.add_argument("--dry-run", action="store_true", help="Verify assets, TOCs, and GUID bindings without modifying files")
    args = parser.parse_args()

    root_dir = Path(args.game_dir).resolve()
    _configure_paths(root_dir)
    if args.dry_run:
        run_dry_check(root_dir)
    else:
        run_install(root_dir)


if __name__ == "__main__":
    main()
