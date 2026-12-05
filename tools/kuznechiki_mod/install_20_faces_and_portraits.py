"""Install the 20 custom Kuznechiki 3D gameface UV textures and 20 512x352 portraits.

Designed to sit alongside `manifest.json`, `gamefaces/male_<headid>.png`,
and `portraits_512/p<pid>.png` inside `kuznechiki_20_faces_and_portraits.zip`.

Requires the NHL24PC/nhl24-headshot-manager `tools/` environment (Python venv
with PIL, numpy, pyswizzle, texture2ddecoder, oodle/headshot_manager, gameface_manager).
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys

from PIL import Image


def _configure_tools_and_paths(game_dir: str, tools_dir: str | None) -> tuple[object, object, callable, bool]:
    """Import headshot_manager / gameface_manager and align ROOT_DIR/BACKUP_DIR to game_dir."""
    resolved_tools = os.path.abspath(tools_dir or os.path.join(game_dir, "tools"))
    if not os.path.isdir(resolved_tools):
        raise FileNotFoundError(f"Tools directory not found: {resolved_tools}")
    if resolved_tools not in sys.path:
        sys.path.insert(0, resolved_tools)

    import headshot_manager as hm
    import logos_manager as lm
    import gameface_manager as gm
    from bc3_encoder import encode_image_to_bc3

    abs_game = os.path.abspath(game_dir)
    root_overridden = os.path.abspath(hm.ROOT_DIR) != abs_game
    if root_overridden:
        hm.ROOT_DIR = abs_game
        hm.BACKUP_DIR = os.path.join(abs_game, "user", "mods_backup", "headshot_manager")
        lm.ROOT_DIR = abs_game
        lm.BACKUP_DIR = os.path.join(abs_game, "user", "mods_backup", "custom_logo")
        lm.META_PATH = os.path.join(lm.BACKUP_DIR, "modified_logos.json")
        gm.ROOT_DIR = abs_game
        gm.BACKUP_DIR = os.path.join(abs_game, "user", "mods_backup", "gamefaces")
        gm.META_PATH = os.path.join(gm.BACKUP_DIR, "modified_gamefaces.json")

    return hm, gm, encode_image_to_bc3, root_overridden


def _clean_portrait_alpha(img: Image.Image) -> Image.Image:
    """Apply the same alpha halo cleanup used by headshot_manager before BC3 encoding."""
    rgba = img.convert("RGBA").resize((512, 352), Image.Resampling.LANCZOS)
    px = rgba.load()
    for y in range(352):
        for x in range(512):
            r, g, b, a = px[x, y]
            if a < 32:
                px[x, y] = (0, 0, 0, 0)
            else:
                a = 255 if a > 224 else (a // 32) * 32
                px[x, y] = (r, g, b, a)
    return rgba


def _pack_portrait_kraken(
    hm: object,
    encode_image_to_bc3: callable,
    img_path: str,
    max_payload: int,
) -> bytes:
    """Pack a 512x352 portrait PNG into an Oodle Kraken payload fitting <= max_payload."""
    import pyswizzle

    base_img = _clean_portrait_alpha(Image.open(img_path))
    candidates = [base_img]
    # Fallback slight posterization only if needed to fit an especially tight slot
    for colors in (192, 128, 96):
        q = base_img.quantize(colors=colors).convert("RGBA")
        candidates.append(q)

    smallest_len = None
    for cand in candidates:
        linear_bc3 = encode_image_to_bc3(cand)
        swizzled = bytes(pyswizzle.ps4_swizzle(linear_bc3, (512, 352), (4, 4), 16))
        best_payload = None
        for lvl in (7, 8, 9):
            comp = hm.oodle_compress_kraken(swizzled, lvl)
            if smallest_len is None or len(comp) < smallest_len:
                smallest_len = len(comp)
            if len(comp) <= max_payload and (best_payload is None or len(comp) < len(best_payload)):
                best_payload = comp
        if best_payload is not None:
            return best_payload

    raise RuntimeError(f"{os.path.basename(img_path)}: Kraken payload {smallest_len} > max_payload {max_payload}")


def install_gamefaces_batch(
    bundle_dir: str,
    players: list[dict],
    gm: object,
    force_rescan: bool,
    dry_run: bool,
) -> None:
    """Verify or install all 20 custom 3D gameface UV textures."""
    slots = gm.scan_generic_head_slots(force_refresh=force_rescan)
    meta = gm.load_modified_gamefaces()

    for idx, entry in enumerate(players, 1):
        hid = int(entry["headid"])
        name = entry["name"]
        img_path = os.path.join(bundle_dir, entry["gameface_file"])
        if hid not in slots:
            raise KeyError(f"Generic head slot male_{hid} not found in game archives")
        if not os.path.isfile(img_path):
            raise FileNotFoundError(img_path)

        slot = slots[hid]
        img_rgb = Image.open(img_path).convert("RGB")
        if img_rgb.size != (1024, 1024):
            img_rgb = img_rgb.resize((1024, 1024), Image.Resampling.LANCZOS)

        orig_limit = int(entry.get("gf_orig_slot_bytes") or slot["size"])
        if dry_run:
            packed = gm._pack_head_uv_autofit(img_rgb, slot, b"")
            status = "OK" if len(packed) <= orig_limit else f"OVER_ORIG({len(packed)}>{orig_limit})"
            print(f"[DRY-RUN gameface {idx:2d}/20] {name:24s} male_{hid}: packed={len(packed):6d} / orig_slot={orig_limit:6d} -> {status}")
            if len(packed) > orig_limit:
                raise RuntimeError(f"male_{hid} exceeds original slot limit ({len(packed)} > {orig_limit})")
            continue

        gm.install_gameface(slot, img_rgb)
        meta[slot["key"]] = {
            "name": name,
            "kind": slot["kind"],
            "headid": hid,
            "slug": "",
        }
        print(f"[INSTALLED gameface {idx:2d}/20] {name:24s} -> male_{hid} (pid {entry['pid']})")

    if not dry_run:
        gm.save_modified_gamefaces(meta)


def install_portraits_batch(
    bundle_dir: str,
    players: list[dict],
    hm: object,
    encode_image_to_bc3: callable,
    force_rescan: bool,
    dry_run: bool,
) -> None:
    """Verify or install all 20 custom 512x352 skater/goalie portraits."""
    slots = hm.scan_portrait_slots(force_refresh=force_rescan)
    meta = hm.load_modified_meta()
    os.makedirs(hm.BACKUP_DIR, exist_ok=True)

    for idx, entry in enumerate(players, 1):
        pid = int(entry["pid"])
        name = entry["name"]
        img_path = os.path.join(bundle_dir, entry["portrait_file"])
        if pid not in slots:
            raise KeyError(f"Portrait slot p{pid} not found in game archives")
        if not os.path.isfile(img_path):
            raise FileNotFoundError(img_path)

        slot = slots[pid]
        max_payload = slot["size"] - 8
        orig_limit = int(entry.get("pt_orig_slot_bytes") or slot["size"]) - 8
        payload = _pack_portrait_kraken(hm, encode_image_to_bc3, img_path, min(max_payload, orig_limit))

        if dry_run:
            print(f"[DRY-RUN portrait {idx:2d}/20] {name:24s} p{pid:5d}: kraken={len(payload):5d} / orig_max={orig_limit:5d} -> OK")
            continue

        bak_path = hm.get_backup_path(pid)
        if not os.path.exists(bak_path):
            orig_blk = hm.read_slot_bytes(slot)
            with open(bak_path, "wb") as bf:
                bf.write(orig_blk)

        hdr = struct.pack(">IBBH", 180224, 0x11, 0x70, len(payload))
        new_blk = (hdr + payload).ljust(slot["size"], b"\x00")
        hm.write_slot_bytes(slot, new_blk)
        meta[str(pid)] = {"name": name, "sha1": hm.sha1_hex(new_blk)}
        print(f"[INSTALLED portrait {idx:2d}/20] {name:24s} -> p{pid} ({len(payload)}/{max_payload} B)")

    if not dry_run:
        hm.save_modified_meta(meta)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Install all 20 Kuznechiki 3D gameface UV textures and 20 512x352 portraits."
    )
    parser.add_argument(
        "--game-dir",
        default=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        help=r"Path to NHL24PC root folder (default: repo root).",
    )
    parser.add_argument(
        "--tools-dir",
        default=None,
        help="Optional explicit path to tools/ containing headshot_manager.py and gameface_manager.py (default: <game-dir>/tools).",
    )
    parser.add_argument(
        "--only",
        choices=("all", "gamefaces", "portraits"),
        default="all",
        help="Install both or only one asset group (default: all).",
    )
    parser.add_argument(
        "--force-rescan",
        action="store_true",
        help="Ignore cached CAS index JSON files and rescan game archives.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Pack and verify slot budgets without modifying CAS or TOC files.",
    )
    args = parser.parse_args()

    bundle_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "roster")
    manifest_path = os.path.join(bundle_dir, "manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        players = json.load(f)["players"]

    hm, gm, encode_image_to_bc3, root_overridden = _configure_tools_and_paths(args.game_dir, args.tools_dir)
    force_rescan = args.force_rescan or root_overridden

    if args.only in ("all", "gamefaces"):
        install_gamefaces_batch(bundle_dir, players, gm, force_rescan, args.dry_run)
    if args.only in ("all", "portraits"):
        install_portraits_batch(bundle_dir, players, hm, encode_image_to_bc3, force_rescan, args.dry_run)

    print("Done." if not args.dry_run else "Dry-run passed cleanly for all selected assets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
