"""Installer, status reporter, and clean restorer for Anchorage Kuznechiki (Arizona tid=22) mod."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import xml.etree.ElementTree as ET

import lz4.frame
import numpy as np
import pyswizzle
from PIL import Image, ImageFilter

MOD_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TOOLS_DIR = os.path.dirname(MOD_DIR)
DEFAULT_ROOT_DIR = os.path.dirname(DEFAULT_TOOLS_DIR)

if DEFAULT_TOOLS_DIR not in sys.path:
    sys.path.insert(0, DEFAULT_TOOLS_DIR)

from bc3_encoder import encode_image_to_bc3
from frostbite_tex import (
    build_swizzled_mipchain,
    compress_kraken_blocks,
    decode_texture_rgba,
    install_texture_slot,
    open_and_unpack,
    resolve_asset_textures,
    restore_texture_slot,
    unpack_kraken_chunk,
)
from headshot_manager import (
    _pack_and_write_chunk185,
    _t3db_mpeg2_crc32,
    decompress_chunk185,
    oodle_compress_kraken,
    oodle_decompress,
    resolve_cas_path,
    resolve_chunk185_location,
)
from kit_manager import (
    ARIZONA_ARENA_DEFS,
    KIT_BUNDLES,
    auto_clean_jersey_relief,
    scan_all_kit_slots,
)
from logos_manager import _bleed_rgb_into_transparent, _find_hdr132_offsets, auto_split_3_colors
from savedata_sync import _extract_lz4_t3db, find_t3db_saves

UI_T22_SUBPATHS: list[str] = [
    "extralargemono",
    "extrasmall",
    "extrasmallmono",
    "hutcardbw",
    "hutcardfreeagency",
    "hutcardmedium",
    "hutcardplayoffs",
    "hutcardsmalllogo",
    "large",
    "largemono",
    "largestylized/left",
    "largestylized/right",
    "medium",
    "mediumglossy",
    "mediumstylized/left",
    "mediumstylized/right",
    "small",
    "smallglossy",
    "smallstylized/left",
    "smallstylized/right",
]

ICE_LOGO_ASSETS: list[tuple[str, str]] = [
    ("arizona", "content/common/logo/arizona/logo_arizona"),
    ("arizona2", "content/common/logo/arizona2/logo_arizona2"),
    ("arizona3", "content/common/logo/arizona3/logo_arizona3"),
]

ALL_MODULES = ("ui_logos", "ice_logos", "db", "arena", "jerseys", "eboot")


def _load_config() -> dict:
    with open(os.path.join(MOD_DIR, "team_config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def _hex_to_int24(hex_str: str) -> int:
    return int(hex_str.lstrip("#"), 16) & 0xFFFFFF


def _backup_root(root_dir: str) -> str:
    return os.path.join(root_dir, "user", "mods_backup", "kuznechiki_mod")


def _crop_pad(im: Image.Image, pad_frac: float = 0.06) -> Image.Image:
    im = im.convert("RGBA")
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)
    w, h = im.size
    side = max(w, h)
    m = int(round(side * pad_frac))
    out = Image.new("RGBA", (side + 2 * m, side + 2 * m), (0, 0, 0, 0))
    out.paste(im, (m + (side - w) // 2, m + (side - h) // 2), im)
    return out


def _make_mono(im: Image.Image) -> Image.Image:
    arr = np.array(im.convert("RGBA"))
    out = np.zeros_like(arr)
    out[..., :3] = 255
    out[..., 3] = arr[..., 3]
    return Image.fromarray(out, "RGBA")


def _locate_pkg02_cas01(root_dir: str) -> str:
    rel = os.path.join("superbundlelayout", "nhl_installpackage_02", "cas_01.cas")
    p_game = os.path.join(root_dir, "game", "Data", "Gen4b", rel)
    if os.path.exists(p_game):
        return p_game
    p_upd = os.path.join(root_dir, "game-UPDATE", "Patch", "Gen4b", rel)
    if os.path.exists(p_upd):
        return p_upd
    raise FileNotFoundError(f"Не найден pkg02/cas_01.cas в {root_dir}")


# ---------------------------------------------------------------------------
# 1. UI Logos (20 teamlogos/*/t22 slots in pkg02/cas_01.cas)
# ---------------------------------------------------------------------------

def _collect_t22_slots(buf: bytes) -> list[dict]:
    found: list[dict] = []
    seen_tex_off: set[int] = set()
    for sub in UI_T22_SUBPATHS:
        ap = f"ui/textures/common/teamlogos/{sub}/t22".encode("ascii")
        pos = 0
        while True:
            idx = buf.find(ap, pos)
            if idx == -1:
                break
            pos = idx + len(ap)
            for ho in _find_hdr132_offsets(buf, idx):
                u, _flh, co, c16 = struct.unpack(">IBBH", buf[ho:ho + 8])
                hsz = 8 + (((co & 0x0F) << 16) | c16)
                p = ho + hsz
                if p + 8 > len(buf):
                    continue
                ub, _fb, cob, c16b = struct.unpack(">IBBH", buf[p:p + 8])
                cpb = ((cob & 0x0F) << 16) | c16b
                if (cob & 0xF0) != 0x70 or not (64 <= ub <= 262144) or not (8 <= cpb < 300000):
                    continue
                hdec = oodle_decompress(buf[ho + 8:ho + hsz], 132)
                w, h = struct.unpack("<HH", hdec[22:26])
                fmt = hdec[12]
                tex_off = p
                if tex_off in seen_tex_off:
                    break
                seen_tex_off.add(tex_off)
                blks: list[tuple[int, int, int]] = []
                cur_p = tex_off
                raw_sum = 0
                while cur_p + 8 <= len(buf):
                    u2, f2, c2, cc2 = struct.unpack(">IBBH", buf[cur_p:cur_p + 8])
                    cp2 = ((c2 & 0x0F) << 16) | cc2
                    if (c2 & 0xF0) == 0x70 and 64 <= u2 <= 262144 and 8 <= cp2 < 300000:
                        blks.append((u2, f2, cp2))
                        raw_sum += u2
                        cur_p += 8 + cp2
                        if u2 < 262144:
                            break
                    else:
                        break
                total_sz = cur_p - tex_off
                found.append({
                    "sub": sub,
                    "w": w,
                    "h": h,
                    "fmt": fmt,
                    "tex_off": tex_off,
                    "total_sz": total_sz,
                    "raw_sum": raw_sum,
                    "blocks": blks,
                })
                break
    return found


def _fit_ui_t22_slot(base_raw: Image.Image, w: int, h: int, blks: list[tuple[int, int, int]], is_mono: bool) -> bytes:
    sw, sh = ((w + 31) // 32) * 32, ((h + 31) // 32) * 32
    pads = [0.06, 0.12] if not is_mono else [0.06, 0.12, 0.18]
    for pf in pads:
        src = _crop_pad(base_raw, pf)
        if is_mono:
            src = _make_mono(src)
        canvas0 = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        sc = min(w / src.width, h / src.height)
        rw, rh = max(1, int(round(src.width * sc))), max(1, int(round(src.height * sc)))
        rs = src.resize((rw, rh), Image.Resampling.LANCZOS)
        canvas0.paste(rs, ((w - rw) // 2, (h - rh) // 2), rs)

        arr0 = np.array(canvas0)
        arr0[arr0[..., 3] < 24, 3] = 0
        cands: list[Image.Image] = []
        if is_mono:
            cands.append(Image.fromarray(arr0, "RGBA"))
            for steps in (16, 8, 4, 2):
                a_q = (np.round(arr0[..., 3] / (255.0 / (steps - 1))) * (255.0 / (steps - 1))).clip(0, 255).astype(np.uint8)
                a_q[arr0[..., 3] < 32] = 0
                out = arr0.copy()
                out[..., 3] = a_q
                cands.append(Image.fromarray(out, "RGBA"))
        else:
            # First try subtle transparent border bleed for clean mip filtering
            bled = arr0.copy()
            solid = bled[..., 3] >= 180
            if np.any(solid) and np.any(~solid):
                rgb_b = _bleed_rgb_into_transparent(bled[..., :3], solid, radius=4)
                bled[~solid, :3] = rgb_b[~solid]
            cands.append(Image.fromarray(bled, "RGBA"))
            cands.append(Image.fromarray(arr0, "RGBA"))

            clean = Image.fromarray(arr0, "RGBA")
            bin_a = np.where(arr0[..., 3] >= 128, 255, 0).astype(np.uint8)
            for nc in (128, 64, 48, 32, 24, 16, 8):
                q_rgb = np.array(clean.convert("RGB").quantize(colors=nc, method=Image.Quantize.MEDIANCUT).convert("RGB"))
                a_ch = arr0[..., 3] if nc >= 32 else bin_a
                cands.append(Image.fromarray(np.dstack([q_rgb, a_ch]), "RGBA"))

        for cand in cands:
            sw_img = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
            sw_img.paste(cand, (0, 0), cand)
            bc3 = encode_image_to_bc3(sw_img)
            swz = bytes(pyswizzle.ps4_swizzle(bc3, (sw, sh), (4, 4), 16))
            packed = bytearray()
            ok = True
            for i, (u_blk, fl_blk, cap_blk) in enumerate(blks):
                part = swz[i * 262144:i * 262144 + u_blk]
                comp = oodle_compress_kraken(part, 9)
                if len(comp) > cap_blk:
                    ok = False
                    break
                c_b = 0x70 | ((len(comp) >> 16) & 0x0F)
                packed.extend(struct.pack(">IBBH", u_blk, fl_blk, c_b, len(comp) & 0xFFFF))
                packed.extend(comp)
            if ok:
                return bytes(packed)
    raise RuntimeError(f"Не удалось ужать t22 UI слот {w}x{h} в лимит блоков {[b[2] for b in blks]}")


def install_ui_logos(root_dir: str) -> int:
    cas_p = _locate_pkg02_cas01(root_dir)
    with open(cas_p, "rb") as f:
        buf = f.read()
    slots = _collect_t22_slots(buf)
    if len(slots) < 20:
        raise RuntimeError(f"Найдено только {len(slots)}/20 слотов t22 в {cas_p}")

    assets_dir = os.path.join(MOD_DIR, "assets")
    im_2d = Image.open(os.path.join(assets_dir, "logo.png")).convert("RGBA")
    im_3d_l = Image.open(os.path.join(assets_dir, "logo_3d_L.png")).convert("RGBA")
    im_3d_r = Image.open(os.path.join(assets_dir, "logo_3d_R.png")).convert("RGBA")

    bak_dir = os.path.join(_backup_root(root_dir), "ui_logos")
    os.makedirs(bak_dir, exist_ok=True)
    bak_meta_p = os.path.join(bak_dir, "t22_orig.json")
    if not os.path.exists(bak_meta_p):
        meta = []
        for s in slots:
            orig_blob = buf[s["tex_off"]:s["tex_off"] + s["total_sz"]]
            fname = f"{s['sub'].replace('/', '_')}_{s['tex_off']:08x}.bin"
            with open(os.path.join(bak_dir, fname), "wb") as bf:
                bf.write(orig_blob)
            meta.append({
                "sub": s["sub"],
                "tex_off": s["tex_off"],
                "total_sz": s["total_sz"],
                "bin": fname,
            })
        with open(bak_meta_p, "w", encoding="utf-8") as mf:
            json.dump({"cas_rel": os.path.relpath(cas_p, root_dir), "slots": meta}, mf, indent=2)

    patched = 0
    with open(cas_p, "r+b") as f:
        for s in slots:
            sub = s["sub"]
            is_mono = ("mono" in sub) or (sub == "hutcardbw")
            if sub.endswith("/left"):
                src = im_3d_l
            elif sub.endswith("/right"):
                src = im_3d_r
            else:
                src = im_2d
            packed = _fit_ui_t22_slot(src, s["w"], s["h"], s["blocks"], is_mono=is_mono)
            if len(packed) > s["total_sz"]:
                raise RuntimeError(f"{sub}: {len(packed)} > {s['total_sz']}")
            f.seek(s["tex_off"])
            f.write(packed.ljust(s["total_sz"], b"\x00"))
            patched += 1
        f.flush()
    return patched


def restore_ui_logos(root_dir: str) -> int:
    bak_dir = os.path.join(_backup_root(root_dir), "ui_logos")
    bak_meta_p = os.path.join(bak_dir, "t22_orig.json")
    if not os.path.exists(bak_meta_p):
        return 0
    with open(bak_meta_p, "r", encoding="utf-8") as mf:
        meta = json.load(mf)
    cas_p = os.path.join(root_dir, meta["cas_rel"])
    restored = 0
    with open(cas_p, "r+b") as f:
        for item in meta["slots"]:
            blob = open(os.path.join(bak_dir, item["bin"]), "rb").read()
            f.seek(item["tex_off"])
            f.write(blob)
            restored += 1
        f.flush()
    return restored


# ---------------------------------------------------------------------------
# 2. Ice & 3D Crest Logos (content/common/logo/arizona* in pkg05/contentsb.toc)
# ---------------------------------------------------------------------------

def _build_logo_normal_and_coeff(logo_1024: Image.Image) -> tuple[Image.Image, Image.Image]:
    """Generate beveled BC5 normal map and subtle satin/metallic coeff map from RGBA logo."""
    arr = np.array(logo_1024.convert("RGBA")).astype(np.float32)
    a = arr[..., 3] / 255.0
    lum = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]) / 255.0

    # Smooth silhouette relief heightmap (0 outside, elevated beveled dome inside)
    sil_blur = np.array(Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4.0))).astype(np.float32) / 255.0
    height = sil_blur * 0.75 + lum * a * 0.25
    gy, gx = np.gradient(height)
    nx = np.clip(128.0 - gx * 165.0, 24.0, 232.0)
    ny = np.clip(128.0 - gy * 165.0, 24.0, 232.0)

    nrm = np.zeros((1024, 1024, 4), dtype=np.uint8)
    nrm[..., 0] = nx.astype(np.uint8)
    nrm[..., 1] = ny.astype(np.uint8)
    nrm[..., 2] = 0
    nrm[..., 3] = 255

    # Coeff: R ~ 127 neutral, G/B slightly brighter (~45) on bronze outlines (warm yellow/tan) and (~20) on crest fill
    is_gold = (arr[..., 0] > 125) & (arr[..., 1] > 105) & (arr[..., 2] < 120) & (a > 0.3)
    gloss = np.where(is_gold, 46.0, np.where(a > 0.3, 22.0, 11.0))
    cof = np.zeros((1024, 1024, 4), dtype=np.uint8)
    cof[..., 0] = 127
    cof[..., 1] = gloss.astype(np.uint8)
    cof[..., 2] = gloss.astype(np.uint8)
    cof[..., 3] = 255

    return Image.fromarray(nrm, "RGBA"), Image.fromarray(cof, "RGBA")


def _classify_ice_color_slots(slots: list[dict], folder: str, bak_dir: str) -> dict[int, str]:
    """Classify slots in a content/common/logo/*/_color bundle deterministically from .orig bytes."""
    map_path = os.path.join(bak_dir, f"{folder}_color_roles.json")
    if os.path.exists(map_path):
        with open(map_path, "r", encoding="utf-8") as f:
            raw_map = json.load(f)
        return {int(k): v for k, v in raw_map.items()}

    roles: dict[int, str] = {}
    recolor_count = 0
    for idx, s in enumerate(slots):
        if s["orig_full_sz"] <= 64:
            roles[idx] = "empty"
            continue
        im = decode_texture_rgba(open_and_unpack(s), s["w"], s["h"], s["fmt"])
        arr = np.array(im)[..., :3].astype(np.int16)
        if arr.max() < 10:
            roles[idx] = "empty"
            continue
        diff_rg = int(np.abs(arr[..., 0] - arr[..., 1]).max())
        diff_gb = int(np.abs(arr[..., 1] - arr[..., 2]).max())
        if diff_rg <= 16 and diff_gb <= 16:
            roles[idx] = "alpha"
            continue
        # Check whether channels are binary/primary-dominated (recolor) vs rich color
        is_pure_ch = (
            ((arr[..., 0] > 180) & (arr[..., 1] < 35) & (arr[..., 2] < 35))
            | ((arr[..., 1] > 180) & (arr[..., 0] < 35) & (arr[..., 2] < 35))
            | ((arr[..., 2] > 180) & (arr[..., 0] < 35) & (arr[..., 1] < 35))
            | ((arr[..., 0] < 25) & (arr[..., 1] < 25) & (arr[..., 2] < 25))
        )
        pure_frac = float(is_pure_ch.mean())
        if s["fmt"] == 0x37 or (pure_frac < 0.85 and arr[..., 2].max() > 100 and s["orig_full_sz"] > 10000):
            roles[idx] = "color"
        else:
            recolor_count += 1
            roles[idx] = f"recolor{recolor_count}"

    # Fallback check: if "color" not yet assigned, pick highest non-pure-primary slot
    if "color" not in roles.values():
        cands = [i for i, r in roles.items() if r.startswith("recolor")]
        if cands:
            best_i = max(cands, key=lambda i: slots[i]["orig_full_sz"])
            roles[best_i] = "color"

    os.makedirs(bak_dir, exist_ok=True)
    with open(map_path, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in roles.items()}, f, indent=2)
    return roles


def _fit_slot_image_inplace(slot: dict, img: Image.Image) -> Image.Image:
    """Fit image into slot['orig_full_sz'] so install_texture_slot stays strictly in-place (<1 GiB)."""
    limit = int(slot["orig_full_sz"])
    if slot["orig_full_off"] >= 0x40000000 or limit <= 100:
        raise RuntimeError(
            f"Слот {slot['asset_path']} уже вне диапазона <1 GiB или слишком мал: off={slot['orig_full_off']} sz={limit}"
        )

    with open(slot["cas_path"], "rb") as f:
        f.seek(slot["orig_full_off"])
        orig_packed = f.read(limit)
    orig_raw, _ = unpack_kraken_chunk(orig_packed, 0, len(orig_packed))
    tail_bytes = orig_raw[-6144:] if len(orig_raw) >= 6144 else orig_raw

    w, h, fmt, unc_sum = slot["w"], slot["h"], slot["fmt"], slot["unc_sum"]

    def _pack_len(cand: Image.Image) -> int:
        swz = build_swizzled_mipchain(cand, w, h, fmt, unc_sum, tail_bytes)
        packed, _ = compress_kraken_blocks(swz)
        return len(packed)

    base_rgba = img.convert("RGBA")
    if base_rgba.size != (w, h):
        base_rgba = base_rgba.resize((w, h), Image.Resampling.LANCZOS)

    arr0 = np.array(base_rgba)
    is_constant = bool(arr0[..., :3].max() == arr0[..., :3].min())
    px_area = w * h

    # Skip hopeless large scales when byte budget is tiny (saves dozens of texconv subprocesses)
    if is_constant or limit >= px_area // 8:
        sz = _pack_len(base_rgba)
        if sz <= limit:
            return base_rgba

    if fmt == 0x3F:
        ladder = [(0.5, None), (0.25, None), (0.125, None), (0.0625, None)]
    else:
        ladder = [
            (0.5, 32),
            (0.375, 32),
            (0.25, None),
            (0.25, 32),
            (0.25, 16),
            (0.1875, 16),
            (0.125, 16),
            (0.125, 8),
            (0.0625, 4),
        ]
        if px_area >= 1024 * 1024 and limit < 10000:
            ladder = ladder[2:]  # skip 0.5 / 0.375 for <10KB slots on 1024x1024
        elif limit >= 40000:
            ladder = [(1.0, None), (0.5, None)] + ladder

    for sc, nc in ladder:
        if sc == 1.0:
            cand = base_rgba
        else:
            sw, sh = max(4, int(round(w * sc))), max(4, int(round(h * sc)))
            small = base_rgba.resize((sw, sh), Image.Resampling.LANCZOS)
            s_arr = np.array(small)
            has_alpha = bool(np.any(s_arr[..., 3] < 250))
            if nc is None:
                work = small
            else:
                q_rgb = np.array(
                    small.convert("RGB").quantize(colors=nc, method=Image.Quantize.MEDIANCUT).convert("RGB")
                )
                a_ch = s_arr[..., 3]
                if has_alpha and nc <= 32:
                    a_ch = np.where(a_ch >= 128, 255, 0).astype(np.uint8)
                work = Image.fromarray(np.dstack([q_rgb, a_ch]), "RGBA")
            # NEAREST keeps uniform 4x4 BC1 blocks so Oodle compresses 3-5x smaller without edge blur
            cand = work.resize((w, h), Image.Resampling.NEAREST)
        sz = _pack_len(cand)
        if sz <= limit:
            return cand

    raise RuntimeError(
        f"Не удалось ужать текстуру {slot['asset_path']} ({w}x{h}, fmt={fmt:#x}) в лимит {limit} байт"
    )


def install_ice_logos(root_dir: str) -> int:
    logo_raw = Image.open(os.path.join(MOD_DIR, "assets", "logo.png")).convert("RGBA")
    framed = _crop_pad(logo_raw, 0.05).resize((1024, 1024), Image.Resampling.LANCZOS)
    f_arr = np.array(framed)
    solid = f_arr[..., 3] >= 200
    rgb_bled = _bleed_rgb_into_transparent(f_arr[..., :3], solid, radius=10)
    color_img = Image.fromarray(np.dstack([rgb_bled, np.full((1024, 1024), 255, dtype=np.uint8)]), "RGBA")
    # Dark matte under alpha edge for clean BC1 filtering without neon halo
    col_comp = Image.new("RGBA", (1024, 1024), (10, 13, 11, 255))
    col_comp.paste(framed, (0, 0), framed)
    # Keep color_img for color slot; black-backed framed prevents edge halos in 2D fallback too
    alpha_img, recolor1_img, _centers = auto_split_3_colors(framed)
    black_img = Image.new("RGBA", (1024, 1024), (0, 0, 0, 255))
    normal_img, coeff_img = _build_logo_normal_and_coeff(framed)

    bak_dir = os.path.join(_backup_root(root_dir), "ice_logos")
    if os.path.isdir(bak_dir):
        restore_ice_logos(root_dir)
    g_cas = os.path.join("superbundlelayout", "nhl_installpackage_05", "cas_01.cas")
    installed = 0

    for folder, base in ICE_LOGO_ASSETS:
        c_slots = resolve_asset_textures(f"{base}_color", g_cas, "contentsb.toc", root_dir=root_dir, group_idx=0)
        role_map = _classify_ice_color_slots(c_slots, folder, bak_dir)
        for idx, slot in enumerate(c_slots):
            sem = role_map.get(idx, "empty")
            if sem == "empty":
                continue
            elif sem == "alpha":
                src_im = alpha_img.convert("RGBA")
            elif sem == "recolor1":
                src_im = recolor1_img.convert("RGBA")
            elif sem.startswith("recolor"):
                src_im = black_img
            else:
                src_im = col_comp
            _off, n_sz = install_texture_slot(slot, _fit_slot_image_inplace(slot, src_im), bak_dir)
            installed += 1
            print(f"  [ice_logos] {folder}_color[{idx}] ({sem}) -> {n_sz}/{slot['orig_full_sz']}B", flush=True)

        n_slots = resolve_asset_textures(f"{base}_normal", g_cas, "contentsb.toc", root_dir=root_dir, group_idx=0)
        for idx, slot in enumerate(n_slots):
            _off, n_sz = install_texture_slot(slot, _fit_slot_image_inplace(slot, normal_img), bak_dir)
            installed += 1
            print(f"  [ice_logos] {folder}_normal[{idx}] -> {n_sz}/{slot['orig_full_sz']}B", flush=True)

        k_slots = resolve_asset_textures(f"{base}_coeff", g_cas, "contentsb.toc", root_dir=root_dir, group_idx=0)
        for idx, slot in enumerate(k_slots):
            _off, n_sz = install_texture_slot(slot, _fit_slot_image_inplace(slot, coeff_img), bak_dir)
            installed += 1
            print(f"  [ice_logos] {folder}_coeff[{idx}] -> {n_sz}/{slot['orig_full_sz']}B", flush=True)

    # Center ice logo (arenaid=22): content/worlds/rink/textures/centerlogo/ice_centerlogo_22_color
    center_ice_png = os.path.join(MOD_DIR, "assets", "ice_centerlogo_22_color.png")
    if os.path.exists(center_ice_png):
        ci_img = Image.open(center_ice_png).convert("RGBA")
        ci_g_cas = os.path.join("superbundlelayout", "nhl_installpackage_02", "cas_03.cas")
        ci_u_cas = os.path.join("superbundlelayout", "nhl_installpackage_02", "cas_02.cas")
        ci_slots = resolve_asset_textures(
            "content/worlds/rink/textures/centerlogo/ice_centerlogo_22_color",
            ci_g_cas,
            "contentlaunchsb.toc",
            ci_u_cas,
            "contentlaunchsb.toc",
            root_dir=root_dir,
            group_idx=0,
        )
        for idx, slot in enumerate(ci_slots):
            _off, n_sz = install_texture_slot(slot, _fit_slot_image_inplace(slot, ci_img), bak_dir)
            installed += 1
            print(f"  [ice_logos] ice_centerlogo_22_color[{idx}] -> {n_sz}/{slot['orig_full_sz']}B", flush=True)

    return installed


def restore_ice_logos(root_dir: str) -> int:
    bak_dir = os.path.join(_backup_root(root_dir), "ice_logos")
    if not os.path.isdir(bak_dir):
        return 0
    g_cas = os.path.join("superbundlelayout", "nhl_installpackage_05", "cas_01.cas")
    restored = 0
    for _folder, base in ICE_LOGO_ASSETS:
        for sfx in ("_color", "_normal", "_coeff"):
            for slot in resolve_asset_textures(f"{base}{sfx}", g_cas, "contentsb.toc", root_dir=root_dir, group_idx=0):
                if restore_texture_slot(slot, bak_dir):
                    restored += 1
    ci_g_cas = os.path.join("superbundlelayout", "nhl_installpackage_02", "cas_03.cas")
    ci_u_cas = os.path.join("superbundlelayout", "nhl_installpackage_02", "cas_02.cas")
    for slot in resolve_asset_textures(
        "content/worlds/rink/textures/centerlogo/ice_centerlogo_22_color",
        ci_g_cas, "contentlaunchsb.toc", ci_u_cas, "contentlaunchsb.toc",
        root_dir=root_dir, group_idx=0,
    ):
        if restore_texture_slot(slot, bak_dir):
            restored += 1
    return restored


# ---------------------------------------------------------------------------
# 3. Database Chunk 185 (kOtt, StEO, vzos, xjgw, hHbv, TPhA)
# ---------------------------------------------------------------------------

def _parse_t3db_layout(
    chunk: bytes,
    fallback_rlow: dict[str, dict[str, int]] | None = None,
) -> tuple[dict[str, tuple[int, int]], dict[str, dict[str, tuple]], dict[str, dict[str, int]]]:
    db_off = chunk.find(b"DB\x00\x08")
    if db_off == -1:
        raise RuntimeError("Сигнатура DB\\x00\\x08 не найдена в T3DB")
    xml_start = chunk.find(b"<database", 0, db_off)
    schema_rlow: dict[str, dict[str, int]] = {k: dict(v) for k, v in (fallback_rlow or {}).items()}
    if xml_start != -1:
        root = ET.fromstring(chunk[xml_start:db_off].decode("latin-1"))
        for tbl in root.findall(".//table"):
            sn = tbl.attrib.get("shortname")
            if sn:
                schema_rlow[sn] = {
                    f_el.attrib["shortname"]: int(f_el.attrib.get("rangelow", "0"))
                    for f_el in tbl.findall(".//field")
                    if "shortname" in f_el.attrib
                }

    _magic, _u1, db_sz, _u2, tbl_count, _u3 = struct.unpack_from("<4sIIIII", chunk, db_off)
    dir_start = db_off + 24
    dir_end = dir_start + tbl_count * 8
    tbl_list = sorted(
        (
            dir_end + struct.unpack_from("<4sI", chunk, dir_start + i * 8)[1],
            chunk[dir_start + i * 8:dir_start + i * 8 + 4].decode("latin-1"),
        )
        for i in range(tbl_count)
    )

    bounds: dict[str, tuple[int, int]] = {}
    fields_by_tbl: dict[str, dict[str, tuple]] = {}
    for idx, (toff, tname) in enumerate(tbl_list):
        if idx + 1 < len(tbl_list):
            tend = tbl_list[idx + 1][0]
        else:
            hdr_last = struct.unpack_from("<10I", chunk, toff)
            max_r = hdr_last[5] & 0xFFFF
            tend = toff + 40 + hdr_last[7] * 16 + max_r * hdr_last[2]
        bounds[tname] = (toff, tend)

        if tname in ("kOtt", "StEO", "vzos", "xjgw", "hHbv", "TPhA"):
            hdr = struct.unpack_from("<10I", chunk, toff)
            num_f = hdr[7]
            fmap: dict[str, tuple] = {}
            for fi in range(num_f):
                ft, boff, fsn_b, bdepth = struct.unpack_from("<II4sI", chunk, toff + 40 + fi * 16)
                fsn = fsn_b.decode("latin-1")
                rlow = schema_rlow.get(tname, {}).get(fsn, 0)
                fmap[fsn] = (ft, boff, bdepth, rlow)
            fields_by_tbl[tname] = fmap

    return bounds, fields_by_tbl, schema_rlow


def _read_field(rec: bytes, val_le: int, finfo: tuple) -> int | str:
    ft, boff, bdepth, rlow = finfo
    if ft == 0:
        return rec[boff // 8:boff // 8 + bdepth // 8].split(b"\x00", 1)[0].decode("utf-8", "replace")
    return ((val_le >> boff) & ((1 << bdepth) - 1)) + rlow


def _set_str_field(buf: bytearray, pos: int, finfo: tuple, text: str) -> None:
    _ft, boff, bdepth, _rlow = finfo
    max_bytes = bdepth // 8
    raw = text.strip().encode("utf-8")[:max_bytes - 1]
    buf[pos + boff // 8:pos + boff // 8 + max_bytes] = raw.ljust(max_bytes, b"\x00")


def _update_int_fields(val_le: int, fmap: dict[str, tuple], updates: dict[str, int]) -> int:
    for fsn, val in updates.items():
        if fsn in fmap:
            _ft, boff, bdepth, rlow = fmap[fsn]
            mask = (1 << bdepth) - 1
            raw_v = (int(val) - rlow) & mask
            val_le = (val_le & ~(mask << boff)) | (raw_v << boff)
    return val_le


def _active_globals_toc(root_dir: str) -> str:
    p_upd = os.path.join(root_dir, "game-UPDATE", "Patch", "Gen4b", "globals.toc")
    if os.path.exists(p_upd):
        return p_upd
    return os.path.join(root_dir, "game", "Data", "Gen4b", "globals.toc")


def _patch_t3db_team_tables(
    buf: bytearray,
    cfg: dict,
    fallback_rlow: dict[str, dict[str, int]] | None = None,
) -> tuple[dict[str, int], list[dict], dict[str, dict[str, int]]]:
    """Patch kOtt/StEO/vzos/xjgw/hHbv/TPhA for teamid=22 inside any T3DB buffer and recompute CRCs."""
    orig_bytes = bytes(buf)
    bounds, fmaps, schema_rlow = _parse_t3db_layout(orig_bytes, fallback_rlow=fallback_rlow)
    present_tables = [tn for tn in ("kOtt", "StEO", "vzos", "xjgw", "hHbv", "TPhA") if tn in bounds]

    for tn in present_tables:
        toff, tend = bounds[tn]
        stored_crc = struct.unpack_from("<I", orig_bytes, tend)[0]
        calc_crc = _t3db_mpeg2_crc32(orig_bytes[toff + 40:tend])
        if stored_crc != calc_crc:
            raise RuntimeError(f"Предпроверка CRC32 таблицы {tn} не прошла: {stored_crc:#x} != {calc_crc:#x}")

    saved_rows: list[dict] = []
    stats: dict[str, int] = {}

    def _record_row(tn: str, rec_off: int, rec_sz: int) -> None:
        saved_rows.append({"table": tn, "rec_off": rec_off, "orig_hex": orig_bytes[rec_off:rec_off + rec_sz].hex()})

    c_primary = _hex_to_int24(cfg["palette"]["primary"])
    c_secondary = _hex_to_int24(cfg["palette"]["secondary"])
    c_tertiary = _hex_to_int24(cfg["palette"]["tertiary"])
    c_dark = _hex_to_int24(cfg["palette"]["dark_emerald"])
    c_amber = _hex_to_int24(cfg["palette"]["amber_accent"])
    c_white = 0xECEEEC
    c_obsid = 0x1C201E

    if "kOtt" in bounds:
        toff, _ = bounds["kOtt"]
        hdr = struct.unpack_from("<10I", orig_bytes, toff)
        rec_sz, cur_rec, num_f = hdr[2], (hdr[5] >> 16) & 0xFFFF, hdr[7]
        rbase = toff + 40 + num_f * 16
        fm = fmaps["kOtt"]
        n_kott = 0
        for ri in range(cur_rec):
            pos = rbase + ri * rec_sz
            rec = bytes(buf[pos:pos + rec_sz])
            val_le = int.from_bytes(rec, "little")
            if _read_field(rec, val_le, fm["vfEq"]) == cfg["teamid"]:
                _record_row("kOtt", pos, rec_sz)
                _set_str_field(buf, pos, fm["bhQD"], cfg["cityname"])
                _set_str_field(buf, pos, fm["cXHn"], cfg.get("nickname", cfg["teamname"]))
                _set_str_field(buf, pos, fm["AUsv"], cfg["teamname"])
                _set_str_field(buf, pos, fm["xsnn"], cfg["abbrname"])
                _set_str_field(buf, pos, fm["rbPR"], cfg["artabbr"])
                val_le = int.from_bytes(buf[pos:pos + rec_sz], "little")
                val_le = _update_int_fields(val_le, fm, {
                    "XooE": c_primary, "FRXv": c_secondary, "BOoj": c_tertiary, "niVV": 0x0A0D0B,
                    "tBBf": c_primary, "wQkS": c_secondary, "jVAK": c_tertiary,
                    "dmdk": c_primary, "eYeY": c_secondary, "Vdyt": c_tertiary,
                })
                buf[pos:pos + rec_sz] = val_le.to_bytes(rec_sz, "little")
                n_kott += 1
        stats["kOtt"] = n_kott

    if "StEO" in bounds:
        toff, _ = bounds["StEO"]
        hdr = struct.unpack_from("<10I", orig_bytes, toff)
        rec_sz, cur_rec, num_f = hdr[2], (hdr[5] >> 16) & 0xFFFF, hdr[7]
        rbase = toff + 40 + num_f * 16
        fm = fmaps["StEO"]
        n_steo = 0
        for ri in range(cur_rec):
            pos = rbase + ri * rec_sz
            rec = bytes(buf[pos:pos + rec_sz])
            val_le = int.from_bytes(rec, "little")
            if _read_field(rec, val_le, fm["vfEq"]) == cfg["arenaid"] or _read_field(rec, val_le, fm["ouSN"]) == cfg["arenaid"]:
                _record_row("StEO", pos, rec_sz)
                _set_str_field(buf, pos, fm["bAFc"], cfg["arena_name"])
                _set_str_field(buf, pos, fm["bhQD"], cfg["arena_city"])
                val_le = int.from_bytes(buf[pos:pos + rec_sz], "little")
                val_le = _update_int_fields(val_le, fm, {"VKwr": c_primary})
                buf[pos:pos + rec_sz] = val_le.to_bytes(rec_sz, "little")
                n_steo += 1
        stats["StEO"] = n_steo

    if "vzos" in bounds:
        vzos_palette = [c_primary, c_secondary, c_tertiary, c_white, c_dark, c_amber]
        toff, _ = bounds["vzos"]
        hdr = struct.unpack_from("<10I", orig_bytes, toff)
        rec_sz, cur_rec, num_f = hdr[2], (hdr[5] >> 16) & 0xFFFF, hdr[7]
        rbase = toff + 40 + num_f * 16
        fm = fmaps["vzos"]
        n_vzos = 0
        for ri in range(cur_rec):
            pos = rbase + ri * rec_sz
            rec = bytes(buf[pos:pos + rec_sz])
            val_le = int.from_bytes(rec, "little")
            if _read_field(rec, val_le, fm["dXSB"]) == cfg["teamid"]:
                _record_row("vzos", pos, rec_sz)
                cid = _read_field(rec, val_le, fm["ApfX"])
                col = vzos_palette[cid % len(vzos_palette)]
                val_le = _update_int_fields(val_le, fm, {"JGvq": col})
                buf[pos:pos + rec_sz] = val_le.to_bytes(rec_sz, "little")
                n_vzos += 1
        stats["vzos"] = n_vzos

    if "xjgw" in bounds:
        toff, _ = bounds["xjgw"]
        hdr = struct.unpack_from("<10I", orig_bytes, toff)
        rec_sz, cur_rec, num_f = hdr[2], (hdr[5] >> 16) & 0xFFFF, hdr[7]
        rbase = toff + 40 + num_f * 16
        fm = fmaps["xjgw"]
        n_xjgw = 0
        for ri in range(cur_rec):
            pos = rbase + ri * rec_sz
            rec = bytes(buf[pos:pos + rec_sz])
            val_le = int.from_bytes(rec, "little")
            if _read_field(rec, val_le, fm["mCXg"]) == cfg["teamid"]:
                _record_row("xjgw", pos, rec_sz)
                st = _read_field(rec, val_le, fm["cVLR"])
                vr = _read_field(rec, val_le, fm["FccT"])
                keep = (st == 1 and vr in (0, 1))
                changes = {"kKYN": 1 if keep else 0, "yFSM": 1 if keep else 0}
                if st == 1 and vr in (0, 1):
                    changes["XMjH"] = vr
                    changes["UuZg"] = vr
                elif st == 0 and vr in (0, 1):
                    changes["XMjH"] = 10 + vr
                    changes["UuZg"] = 6
                elif st == 2 and vr in (0, 1):
                    # Preserve the old Home/Away entries at the end of the list.
                    changes["XMjH"] = 16 + vr
                val_le = _update_int_fields(val_le, fm, changes)
                buf[pos:pos + rec_sz] = val_le.to_bytes(rec_sz, "little")
                n_xjgw += 1
        stats["xjgw"] = n_xjgw

    if "hHbv" in bounds:
        toff, _ = bounds["hHbv"]
        hdr = struct.unpack_from("<10I", orig_bytes, toff)
        rec_sz, cur_rec, num_f = hdr[2], (hdr[5] >> 16) & 0xFFFF, hdr[7]
        rbase = toff + 40 + num_f * 16
        fm = fmaps["hHbv"]
        zone_keys = [fsn for fsn in ("Sgir", "zZLN", "MSPH", "OeCM", "RdSS", "wkXk", "Pnby", "HwCn", "IzSx", "aoBK", "prFY", "kygm", "rxws", "ZVln", "qOph") if fsn in fm]
        n_hhbv = 0
        for ri in range(cur_rec):
            pos = rbase + ri * rec_sz
            rec = bytes(buf[pos:pos + rec_sz])
            val_le = int.from_bytes(rec, "little")
            if _read_field(rec, val_le, fm["dXSB"]) == cfg["teamid"]:
                _record_row("hHbv", pos, rec_sz)
                eq = _read_field(rec, val_le, fm["jJpM"])
                upd = {}
                for zi, zk in enumerate(zone_keys):
                    cv = _read_field(rec, val_le, fm[zk])
                    r_c, g_c, b_c = (cv >> 16) & 0xFF, (cv >> 8) & 0xFF, cv & 0xFF
                    if eq == -1 or cv == 0:
                        continue
                    if r_c > 210 and g_c > 210 and b_c > 210:
                        upd[zk] = c_white
                    elif r_c < 55 and g_c < 55 and b_c < 55:
                        upd[zk] = c_obsid
                    elif zi in (1, 2, 5, 10, 11):
                        upd[zk] = c_secondary
                    else:
                        upd[zk] = c_primary
                if upd:
                    val_le = _update_int_fields(val_le, fm, upd)
                    buf[pos:pos + rec_sz] = val_le.to_bytes(rec_sz, "little")
                    n_hhbv += 1
        stats["hHbv"] = n_hhbv



    if "TPhA" in bounds:
        toff, _ = bounds["TPhA"]
        hdr = struct.unpack_from("<10I", orig_bytes, toff)
        rec_sz, cur_rec, num_f = hdr[2], (hdr[5] >> 16) & 0xFFFF, hdr[7]
        rbase = toff + 40 + num_f * 16
        fm = fmaps["TPhA"]
        n_tpha = 0
        for ri in range(cur_rec):
            pos = rbase + ri * rec_sz
            rec = bytes(buf[pos:pos + rec_sz])
            val_le = int.from_bytes(rec, "little")
            if _read_field(rec, val_le, fm["mCXg"]) == cfg["teamid"] and _read_field(rec, val_le, fm["wDKB"]) >= 2014:
                _record_row("TPhA", pos, rec_sz)
                _set_str_field(buf, pos, fm["AUsv"], cfg["teamname"])
                _set_str_field(buf, pos, fm["xsnn"], cfg["abbrname"])
                n_tpha += 1
        stats["TPhA"] = n_tpha

    from team_audio_mascot import patch_audio_mascot
    presentation_rows = patch_audio_mascot(buf, schema_rlow, verify_crc=False)
    stats['audio_mascot_rows'] = len(presentation_rows)

    for tn in present_tables:
        toff, tend = bounds[tn]
        crc = _t3db_mpeg2_crc32(bytes(buf[toff + 40:tend]))
        struct.pack_into("<I", buf, tend, crc)

    return stats, saved_rows, schema_rlow


def _rewrite_lz4_save_t3db(save_path: str, raw: bytes, lz_off: int, decomp: bytearray, bak_dir: str) -> None:
    """Preserve every SaveLoad section and rebuild its variable-length INDEX."""
    from presentation_savedata import prepare_save_replacement
    out_data, out_index = prepare_save_replacement(raw, save_path, decomp)
    os.makedirs(bak_dir, exist_ok=True)
    folder = os.path.basename(os.path.dirname(save_path))
    bak_data = os.path.join(bak_dir, f"{folder}_DATA.orig")
    if not os.path.exists(bak_data):
        shutil.copy2(save_path, bak_data)
    idx_path = os.path.join(os.path.dirname(save_path), 'INDEX')
    bak_idx = os.path.join(bak_dir, f"{folder}_INDEX.orig")
    old_index = open(idx_path, 'rb').read() if os.path.exists(idx_path) else None
    if old_index is not None and not os.path.exists(bak_idx):
        shutil.copy2(idx_path, bak_idx)
    try:
        with open(save_path, 'wb') as f: f.write(out_data)
        if out_index is not None:
            with open(idx_path, 'wb') as f: f.write(out_index)
    except Exception:
        with open(save_path, 'wb') as f: f.write(raw)
        if old_index is not None:
            with open(idx_path, 'wb') as f: f.write(old_index)
        raise


def install_db(root_dir: str) -> dict[str, int]:
    cfg = _load_config()
    toc_path = _active_globals_toc(root_dir)
    is_patch, cas_idx, offset, size = resolve_chunk185_location(toc_path)
    cas_path = resolve_cas_path(is_patch, cas_idx, root_dir=root_dir)
    buf = bytearray(decompress_chunk185(cas_path, offset, size))

    bak_dir = os.path.join(_backup_root(root_dir), "db")
    os.makedirs(bak_dir, exist_ok=True)
    db_restore_path = os.path.join(bak_dir, "kuznechiki_db_restore.json")
    toc_bak = os.path.join(bak_dir, "globals.toc.orig")
    if not os.path.exists(toc_bak):
        shutil.copy2(toc_path, toc_bak)

    stats, saved_rows, schema_rlow = _patch_t3db_team_tables(buf, cfg)

    if not os.path.exists(db_restore_path):
        with open(db_restore_path, "w", encoding="utf-8") as rf:
            json.dump({"rows": saved_rows}, rf)

    bak_c185 = os.path.join(bak_dir, "chunk185_pre_kuznechiki.orig")
    _pack_and_write_chunk185(buf, cas_path, cas_idx, offset, size, toc_path, bak_c185)

    # Also patch all active user savedata rosters (RosterCustom*, Franchise*, etc.)
    saves_bak_dir = os.path.join(_backup_root(root_dir), "saves")
    patched_saves = 0
    for sv in find_t3db_saves(root_dir):
        save_path = sv["path"]
        raw = open(save_path, "rb").read()
        parsed = _extract_lz4_t3db(raw, save_path)
        if not parsed:
            continue
        lz_off, dec = parsed
        sv_stats, sv_rows, _ = _patch_t3db_team_tables(dec, cfg, fallback_rlow=schema_rlow)
        if sv_rows:
            os.makedirs(saves_bak_dir, exist_ok=True)
            sv_restore_p = os.path.join(saves_bak_dir, f"kuznechiki_{sv['folder']}_restore.json")
            if not os.path.exists(sv_restore_p):
                with open(sv_restore_p, "w", encoding="utf-8") as srf:
                    json.dump({"path": save_path, "rows": sv_rows}, srf)
            _rewrite_lz4_save_t3db(save_path, raw, lz_off, dec, saves_bak_dir)
            patched_saves += 1
    stats["savedata_files"] = patched_saves
    return stats


def restore_db(root_dir: str) -> int:
    bak_dir = os.path.join(_backup_root(root_dir), "db")
    db_restore_path = os.path.join(bak_dir, "kuznechiki_db_restore.json")
    restored = 0
    if os.path.exists(db_restore_path):
        with open(db_restore_path, "r", encoding="utf-8") as rf:
            saved = json.load(rf)["rows"]

        toc_path = _active_globals_toc(root_dir)
        is_patch, cas_idx, offset, size = resolve_chunk185_location(toc_path)
        cas_path = resolve_cas_path(is_patch, cas_idx, root_dir=root_dir)
        buf = bytearray(decompress_chunk185(cas_path, offset, size))
        bounds, _, _ = _parse_t3db_layout(bytes(buf))

        touched_tables: set[str] = set()
        for item in saved:
            raw_row = bytes.fromhex(item["orig_hex"])
            pos = item["rec_off"]
            buf[pos:pos + len(raw_row)] = raw_row
            touched_tables.add(item["table"])

        for tn in touched_tables:
            toff, tend = bounds[tn]
            crc = _t3db_mpeg2_crc32(bytes(buf[toff + 40:tend]))
            struct.pack_into("<I", buf, tend, crc)

        bak_c185 = os.path.join(bak_dir, "chunk185_pre_kuznechiki.orig")
        _pack_and_write_chunk185(buf, cas_path, cas_idx, offset, size, toc_path, bak_c185)
        restored += len(saved)

    saves_bak_dir = os.path.join(_backup_root(root_dir), "saves")
    if os.path.isdir(saves_bak_dir):
        for fn in sorted(os.listdir(saves_bak_dir)):
            if not (fn.startswith("kuznechiki_") and fn.endswith("_restore.json")):
                continue
            with open(os.path.join(saves_bak_dir, fn), "r", encoding="utf-8") as srf:
                info = json.load(srf)
            save_path = info["path"]
            if not os.path.exists(save_path):
                continue
            raw = open(save_path, "rb").read()
            parsed = _extract_lz4_t3db(raw, save_path)
            if not parsed:
                continue
            lz_off, dec = parsed
            sv_bounds, _, _ = _parse_t3db_layout(bytes(dec))
            touched_sv: set[str] = set()
            for item in info["rows"]:
                raw_row = bytes.fromhex(item["orig_hex"])
                pos = item["rec_off"]
                dec[pos:pos + len(raw_row)] = raw_row
                touched_sv.add(item["table"])
            for tn in touched_sv:
                toff, tend = sv_bounds[tn]
                crc = _t3db_mpeg2_crc32(bytes(dec[toff + 40:tend]))
                struct.pack_into("<I", dec, tend, crc)
            _rewrite_lz4_save_t3db(save_path, raw, lz_off, dec, saves_bak_dir)
            restored += len(info["rows"])
    return restored


# ---------------------------------------------------------------------------
# 4. Arena Textures (worldssb.toc & contentlaunchsb.toc)
# ---------------------------------------------------------------------------

def _iter_arena_slots(root_dir: str) -> list[tuple[dict, dict]]:
    out: list[tuple[dict, dict]] = []
    seen_slots: set[tuple[str, int]] = set()
    specs = list(ARIZONA_ARENA_DEFS)
    # Include banner_roof group_idx=1 (second Arizona banner UV inside the same texture bundle)
    roof_g1 = dict(ARIZONA_ARENA_DEFS[0])
    roof_g1["group_idx"] = 1
    specs.append(roof_g1)

    for adef in specs:
        res = resolve_asset_textures(
            adef["asset"], adef["g_cas"], adef["g_toc"],
            root_dir=root_dir, group_idx=adef.get("group_idx", 0),
        )
        for sl in res:
            if sl["role"] not in adef["roles"]:
                continue
            # metal_painted has a tiny 1815B linear BC7_UNORM micro-grid tile alongside the 512x512 sRGB plate; keep it untouched
            if adef["key"] == "metal_painted" and sl["fmt"] == 0x42 and sl["orig_full_sz"] <= 2500:
                continue
            uid = (sl["cas_path"], sl["orig_full_off"])
            if uid in seen_slots:
                continue
            seen_slots.add(uid)
            out.append((adef, sl))
    return out


def install_arena(root_dir: str) -> int:
    arena_assets = os.path.join(MOD_DIR, "assets", "arena")
    bak_dir = os.path.join(_backup_root(root_dir), "arena")
    if os.path.isdir(bak_dir):
        restore_arena(root_dir)
    installed = 0
    for adef, sl in _iter_arena_slots(root_dir):
        png_p = os.path.join(arena_assets, f"arena_{adef['key']}_{sl['role']}.png")
        if not os.path.exists(png_p):
            raise FileNotFoundError(f"Отсутствует ассет арены: {png_p}")
        img = Image.open(png_p).convert("RGBA")
        _off, n_sz = install_texture_slot(sl, _fit_slot_image_inplace(sl, img), bak_dir)
        installed += 1
        print(f"  [arena] {adef['key']}_{sl['role']} -> {n_sz}/{sl['orig_full_sz']}B", flush=True)
    return installed


def restore_arena(root_dir: str) -> int:
    bak_dir = os.path.join(_backup_root(root_dir), "arena")
    if not os.path.isdir(bak_dir):
        return 0
    restored = 0
    for _adef, sl in _iter_arena_slots(root_dir):
        if restore_texture_slot(sl, bak_dir):
            restored += 1
    return restored


# ---------------------------------------------------------------------------
# 5. Jerseys (auto-clean coyote normal/coeff + custom assets/jerseys/*.png)
# ---------------------------------------------------------------------------

def _install_kit_slot_inplace(sl: dict, img: Image.Image, bak_dir: str) -> None:
    """Pack and write a kit texture strictly in-place (<= orig_full_sz, < 1 GiB CAS limit)."""
    from frostbite_tex import _slot_id

    os.makedirs(bak_dir, exist_ok=True)
    sid = _slot_id(sl)
    bp = os.path.join(bak_dir, f"{sid}_orig.bin")
    mp = os.path.join(bak_dir, f"{sid}_meta.txt")
    off, max_sz = sl["orig_full_off"], sl["orig_full_sz"]
    if off >= 0x40000000:
        raise RuntimeError(f"Слот {sl['asset_path']} уже имеет смещение >= 1 GiB ({off}); сначала откатите TOC.")

    if not os.path.exists(bp):
        with open(sl["cas_path"], "rb") as f:
            f.seek(off)
            orig = f.read(max_sz)
        with open(bp, "wb") as f:
            f.write(orig)
        with open(mp, "w", encoding="utf-8") as f:
            f.write(f"{off},{max_sz}\n")
    else:
        orig = open(bp, "rb").read()

    orig_raw, _ = unpack_kraken_chunk(orig, 0, len(orig))
    tail_bytes = orig_raw[-6144:] if len(orig_raw) >= 6144 else orig_raw
    w, h, fmt, unc_sum = sl["w"], sl["h"], sl["fmt"], sl["unc_sum"]

    def _try_pack(cand_im: Image.Image) -> bytes:
        swz = build_swizzled_mipchain(cand_im.convert("RGBA"), w, h, fmt, unc_sum, tail_bytes)
        packed_bytes, _ = compress_kraken_blocks(swz)
        return packed_bytes

    packed = b""
    if sl["part"] == "sock":
        arr = np.array(img.convert("RGBA").resize((w, h), Image.Resampling.BILINEAR))
        row_rgb = arr[..., :3].mean(axis=1, keepdims=True)
        row_img = Image.fromarray(np.repeat(row_rgb, w, axis=1).astype(np.uint8), "RGB")
        for n_col in (16, 8, 6, 4):
            q_im = row_img.quantize(colors=n_col, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).convert("RGBA")
            packed = _try_pack(q_im)
            if len(packed) <= max_sz:
                break
        else:
            for vh in (256, 128, 64):
                q_im = row_img.resize((w, vh), Image.Resampling.NEAREST).quantize(colors=6, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).resize((w, h), Image.Resampling.NEAREST).convert("RGBA")
                packed = _try_pack(q_im)
                if len(packed) <= max_sz:
                    break
    elif "helm" in sl["part"]:
        packed = _try_pack(img.resize((w, h), Image.Resampling.LANCZOS))
        if len(packed) > max_sz:
            for sc in (0.5, 0.25, 0.125, 0.0625):
                for n_col in (16, 8, 4):
                    tw, th = max(32, int(w * sc)), max(16, int(h * sc))
                    arr = np.array(img.convert("RGBA").resize((tw, th), Image.Resampling.BILINEAR))
                    alpha = np.where(arr[..., 3] > 128, 255, 0).astype(np.uint8)
                    rgb = Image.fromarray(arr[..., :3]).quantize(colors=n_col, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).convert("RGB")
                    cand = Image.fromarray(np.dstack([np.array(rgb), alpha]), "RGBA").resize((w, h), Image.Resampling.NEAREST)
                    packed = _try_pack(cand)
                    if len(packed) <= max_sz:
                        break
                if len(packed) <= max_sz:
                    break
    else:
        packed = _try_pack(img.resize((w, h), Image.Resampling.LANCZOS))
        if len(packed) > max_sz:
            for sc, n_col in (
                (1.0, 64), (1.0, 32), (0.75, 48), (0.5, 48), (0.5, 32), (0.5, 24),
                (0.375, 32), (0.25, 32), (0.25, 16), (0.125, 16),
            ):
                tw, th = max(64, int(w * sc)), max(64, int(h * sc))
                small = img.convert("RGBA").resize((tw, th), Image.Resampling.BILINEAR)
                if sl["role"] == "color":
                    small_rgb = small.convert("RGB").quantize(colors=n_col, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).convert("RGBA")
                    cand = small_rgb.resize((w, h), Image.Resampling.NEAREST)
                else:
                    cand = small.resize((w, h), Image.Resampling.BILINEAR)
                packed = _try_pack(cand)
                if len(packed) <= max_sz:
                    break

    if len(packed) > max_sz:
        raise RuntimeError(f"Не удалось ужать {sl['asset_path']} до {max_sz} байт ({len(packed)} > {max_sz})")

    with open(sl["cas_path"], "r+b") as f:
        f.seek(off)
        f.write(packed.ljust(max_sz, b"\x00"))
        f.flush()


def install_jerseys(root_dir: str, only_parts: set[str] | None = None,
                    only_keys: set[str] | None = None) -> int:
    slots = scan_all_kit_slots(root_dir=root_dir)
    bak_dir = os.path.join(_backup_root(root_dir), "jerseys")
    j_assets = os.path.join(MOD_DIR, "assets", "jerseys")
    installed = 0

    from frostbite_tex import install_texture_slot, restore_texture_slot, _slot_id
    from PIL import ImageFilter

    def _recolor_font_from_alpha(mask_src: Image.Image, fill_rgb: tuple[int, int, int], outline_rgb: tuple[int, int, int]) -> Image.Image:
        """Build crisp outlined font texture using the alpha channel of the original font texture."""
        arr_a = np.array(mask_src.split()[3], dtype=np.uint8)
        fill_mask = (arr_a > 96).astype(np.uint8) * 255
        dilated = Image.fromarray(fill_mask, "L").filter(ImageFilter.MaxFilter(11))
        arr_out = np.array(dilated, dtype=np.uint8)
        rgba = np.zeros((arr_a.shape[0], arr_a.shape[1], 4), dtype=np.uint8)
        rgba[arr_out > 96] = (*outline_rgb, 255)
        rgba[fill_mask > 96] = (*fill_rgb, 255)
        return Image.fromarray(rgba, "RGBA")

    def _font_original_backup(sl: dict) -> str:
        # A re-install may append the encoded chunk, changing the resolved
        # offset and slot ID. Locate the earliest saved source by its metadata.
        basename = os.path.basename(sl["asset_path"])
        matches = []
        for name in os.listdir(bak_dir):
            if not name.endswith("_meta.txt"):
                continue
            with open(os.path.join(bak_dir, name), encoding="utf-8") as meta:
                offset = int(meta.read().split(",", 1)[0])
            identity = f"{basename}_{sl['role']}_{sl['w']}x{sl['h']}_{sl['cas_id']:04x}_{offset:08x}"
            sid = hashlib.sha1(identity.encode()).hexdigest()[:12]
            if name == f"{sid}_meta.txt":
                source = os.path.join(bak_dir, f"{sid}_orig.bin")
                if os.path.exists(source):
                    matches.append((offset, source))
        if not matches:
            raise RuntimeError(f"Missing original font backup: {sl['asset_path']}")
        return min(matches)[1]

    def _recolor_away_font(original: Image.Image) -> Image.Image:
        """Recolour glyph RGB while retaining the source alpha and lime key.

        The source background has alpha ~128; treating alpha >96 as glyph
        painted the entire atlas and left the letters dark.
        """
        import cv2

        rgba = np.array(original.convert("RGBA"), dtype=np.uint8)
        rgb = rgba[:, :, :3]
        background = np.median(np.concatenate((rgb[:24, :24].reshape(-1, 3),
                                                rgb[-24:, -24:].reshape(-1, 3))), axis=0)
        distance = np.max(np.abs(rgb.astype(np.int16) - background.astype(np.int16)), axis=2)
        glyph = (distance > 25).astype(np.uint8)
        glyph = cv2.morphologyEx(glyph, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        inner = cv2.erode(glyph, np.ones((7, 7), np.uint8))
        rgb[glyph != 0] = (10, 13, 11)
        rgb[inner != 0] = (11, 110, 67)
        return Image.fromarray(rgba, "RGBA")

    for skey, sl in slots.items():
        if only_parts is not None and sl["part"] not in only_parts:
            continue
        if only_keys is not None and skey not in only_keys:
            continue
        png_key = skey.removeprefix("nineties_").removeprefix("rbk_")
        # Both home and away pants are black. The older away PNG is green;
        # keep it as an asset, but do not install it for this team.
        if sl["part"] == "pant" and sl["role"] == "color":
            png_key = "home_pant_color"
        if sl["part"] == "sock":
            png_key = f"{sl['kit']}_sock_color"
        custom_png = os.path.join(j_assets, f"{png_key}.png")
        if os.path.exists(custom_png):
            img = Image.open(custom_png).convert("RGBA")
            install_texture_slot(sl, img, bak_dir)
            installed += 1
        elif sl["part"] == "font" and sl["role"] == "color":
            if skey == "nineties_away_font_color" and any(
                other["part"] == "font" and other["role"] == "normal"
                and (other["cas_path"], other["orig_full_off"], other["orig_full_sz"])
                == (sl["cas_path"], sl["orig_full_off"], sl["orig_full_sz"])
                for other in slots.values()
            ):
                # The away glyph atlas and home relief share one chunk entry.
                # Recolouring here also rewrites home relief; leave both intact.
                continue
            font_backup = _font_original_backup(sl)
            backed_up = open(font_backup, "rb").read()
            fraw, _ = unpack_kraken_chunk(backed_up, 0, len(backed_up))
            font_mask_src = decode_texture_rgba(fraw, sl["w"], sl["h"], sl["fmt"])
            if sl["kit"] == "home":
                f_img = _recolor_font_from_alpha(font_mask_src, (16, 18, 16), (184, 138, 68))
            else:
                f_img = _recolor_away_font(font_mask_src)
            install_texture_slot(sl, f_img, bak_dir)
            installed += 1
        elif skey == "nineties_home_pant_coeff":
            away = slots.get("nineties_away_pant_coeff")
            if away is None or (away["cas_path"], away["orig_full_off"], away["orig_full_sz"]) != (sl["cas_path"], sl["orig_full_off"], sl["orig_full_sz"]):
                raise RuntimeError("The historical home/away pant coefficient maps are no longer shared")
            shared = dict(sl)
            shared["toc_targets"] = sl["toc_targets"] + [t for t in away["toc_targets"] if t not in sl["toc_targets"]]
            # The historical material map is red/orange even though the
            # installed colour texture is black. Test a dark neutral material
            # on the one chunk shared by both kits.
            neutral = Image.new("RGBA", (sl["w"], sl["h"]), (16, 16, 16, 255))
            install_texture_slot(shared, neutral, bak_dir)
            installed += 1
        elif skey == "nineties_away_pant_coeff":
            # The shared chunk was installed with both TOC targets above.
            continue
        elif sl["part"] == "jersey" and sl["role"] in ("normal", "coeff"):
            # Always derive cleaned relief from backed-up original so re-installs stay crisp
            bak_bin = os.path.join(bak_dir, f"{_slot_id(sl)}_orig.bin")
            if os.path.exists(bak_bin):
                raw, _ = unpack_kraken_chunk(open(bak_bin, "rb").read(), 0, os.path.getsize(bak_bin))
            else:
                raw = open_and_unpack(sl)
            orig_im = decode_texture_rgba(raw, sl["w"], sl["h"], sl["fmt"])
            cleaned = auto_clean_jersey_relief(orig_im, sl["role"])
            install_texture_slot(sl, cleaned.convert("RGBA"), bak_dir)
            installed += 1
    return installed


def restore_jerseys(root_dir: str) -> int:
    bak_dir = os.path.join(_backup_root(root_dir), "jerseys")
    if not os.path.isdir(bak_dir):
        return 0
    slots = scan_all_kit_slots(root_dir=root_dir)
    restored = 0
    for sl in slots.values():
        if restore_texture_slot(sl, bak_dir):
            restored += 1
    return restored


# ---------------------------------------------------------------------------
# 6. eboot.bin Team Name & Scoreboard Override (kOtt + HUD1 + HUD2 for tid=22 / KZK)
# ---------------------------------------------------------------------------

_EBOOT_SEG_OFF = 0x51D80


def _build_eboot_patches(tid: int, artabbr: str) -> list[dict]:
    art_dw = artabbr.strip().encode("ascii")[:3].ljust(4, b"\x00")
    tid_le = struct.pack("<H", tid & 0xFFFF)

    # 1. kOtt T3DB loader: 0x4DD4D3A (6B) -> 0x8EC75D6 (24B)
    h1_va, h1_ret, c1_va = 0x4DD4D3A, 0x4DD4D40, 0x8EC75D6
    h1_orig = b"\x88\x81\x86\x02\x00\x00"  # mov byte ptr [rcx + 0x286], al
    h1_jmp = b"\xe9" + struct.pack("<i", c1_va - (h1_va + 5)) + b"\x90"
    c1_code = (
        b"\x66\x81\xb9\x60\x02\x00\x00" + tid_le  # cmp word ptr [rcx + 0x260], tid
        + b"\x75\x02\xb0\x01"                      # jne +2; mov al, 1
        + h1_orig
        + b"\xe9" + struct.pack("<i", h1_ret - (c1_va + 24))
    )
    assert len(h1_jmp) == len(h1_orig) == 6 and len(c1_code) == 24

    # 2. Match Scoreboard HUD1: 0x832EEC4 (7B) -> 0x8EC75EE (16B) -> 0x0000111 (12B)
    h2_va, h2_ret, c2a_va, c2b_va = 0x832EEC4, 0x832EECB, 0x8EC75EE, 0x0000111
    h2_orig = b"\x41\x88\x86\xd4\x00\x00\x00"  # mov byte ptr [r14 + 0xd4], al
    h2_jmp = b"\xe9" + struct.pack("<i", c2a_va - (h2_va + 5)) + b"\x90\x90"
    c2a_code = (
        b"\x66\x41\x81\x7e\x02" + tid_le           # cmp word ptr [r14 + 2], tid
        + b"\x75\x02\xb0\x01"                      # jne +2; mov al, 1
        + b"\xe9" + struct.pack("<i", c2b_va - (c2a_va + 16))
    )
    c2b_code = h2_orig + b"\xe9" + struct.pack("<i", h2_ret - (c2b_va + 12))
    assert len(h2_jmp) == len(h2_orig) == 7 and len(c2a_code) == 16 and len(c2b_code) == 12

    # 3. Match Scoreboard HUD2: 0x8332428 (8B) -> 0x0002BD1 (13B) -> 0x0025E11 (9B) -> 0x002F9A1 (13B)
    h3_va, h3_ret, c3a_va, c3b_va, c3c_va = 0x8332428, 0x8332430, 0x0002BD1, 0x0025E11, 0x002F9A1
    h3_orig = b"\x41\x88\x84\x24\xd4\x00\x00\x00"  # mov byte ptr [r12 + 0xd4], al
    h3_jmp = b"\xe9" + struct.pack("<i", c3a_va - (h3_va + 5)) + b"\x90\x90\x90"
    c3a_code = (
        b"\x66\x41\x81\x7c\x24\x02" + tid_le       # cmp word ptr [r12 + 2], tid
        + b"\xe9" + struct.pack("<i", c3b_va - (c3a_va + 13))
    )
    c3b_code = b"\x75\x02\xb0\x01" + b"\xe9" + struct.pack("<i", c3c_va - (c3b_va + 9))
    c3c_code = h3_orig + b"\xe9" + struct.pack("<i", h3_ret - (c3c_va + 13))
    assert len(h3_jmp) == len(h3_orig) == 8 and len(c3a_code) == 13 and len(c3b_code) == 9 and len(c3c_code) == 13

    # 4. TeamHashLoader1 (0x825BD74, 7B) -> 0x8EC88A7 (25B): cmp dword ptr [r14 + 0x80], tid
    tid_dw = struct.pack("<I", tid)
    h4_va, h4_ret, c4_va = 0x825BD74, 0x825BD7B, 0x8EC88A7
    h4_orig = b"\x41\x88\x86\x86\x02\x00\x00"  # mov byte ptr [r14 + 0x286], al
    h4_jmp = b"\xe9" + struct.pack("<i", c4_va - (h4_va + 5)) + b"\x90\x90"
    c4_code = (
        b"\x41\x81\xbe\x80\x00\x00\x00" + tid_dw   # cmp dword ptr [r14 + 0x80], tid
        + b"\x75\x02\xb0\x01"                      # jne +2; mov al, 1
        + h4_orig
        + b"\xe9" + struct.pack("<i", h4_ret - (c4_va + 27))
    )
    # Note: 0x8EC88A7 has 25B, 0x8ECD464 has 28B -> use 0x8ECD464 for c4_va!
    c4_va = 0x8ECD464
    h4_jmp = b"\xe9" + struct.pack("<i", c4_va - (h4_va + 5)) + b"\x90\x90"
    c4_code = (
        b"\x41\x81\xbe\x80\x00\x00\x00" + tid_dw
        + b"\x75\x02\xb0\x01"
        + h4_orig
        + b"\xe9" + struct.pack("<i", h4_ret - (c4_va + 27))
    )
    assert len(h4_jmp) == len(h4_orig) == 7 and len(c4_code) == 27

    return [
        {"va": h1_va, "orig": h1_orig, "patch": h1_jmp, "is_cave": False},
        {"va": c1_va, "orig": None, "patch": c1_code, "is_cave": True},
        {"va": h2_va, "orig": h2_orig, "patch": h2_jmp, "is_cave": False},
        {"va": c2a_va, "orig": None, "patch": c2a_code, "is_cave": True},
        {"va": c2b_va, "orig": None, "patch": c2b_code, "is_cave": True},
        {"va": h3_va, "orig": h3_orig, "patch": h3_jmp, "is_cave": False},
        {"va": c3a_va, "orig": None, "patch": c3a_code, "is_cave": True},
        {"va": c3b_va, "orig": None, "patch": c3b_code, "is_cave": True},
        {"va": c3c_va, "orig": None, "patch": c3c_code, "is_cave": True},
        {"va": h4_va, "orig": h4_orig, "patch": h4_jmp, "is_cave": False},
        {"va": c4_va, "orig": None, "patch": c4_code, "is_cave": True},
    ]


def install_eboot(root_dir: str) -> int:
    cfg = _load_config()
    eb_path = os.path.join(root_dir, "game-UPDATE", "eboot.bin")
    if not os.path.exists(eb_path):
        raise FileNotFoundError(f"Не найден {eb_path}")

    patches = _build_eboot_patches(int(cfg["teamid"]), cfg["artabbr"])
    bak_dir = os.path.join(_backup_root(root_dir), "eboot")
    os.makedirs(bak_dir, exist_ok=True)
    bak_json = os.path.join(bak_dir, "eboot_orig.json")

    with open(eb_path, "r+b") as f:
        already_patched = True
        saved_origs: list[dict] = []
        for p in patches:
            off = _EBOOT_SEG_OFF + p["va"]
            f.seek(off)
            cur = f.read(len(p["patch"]))
            if cur != p["patch"]:
                already_patched = False
            if p["is_cave"]:
                if cur != p["patch"] and not all(b in (0xCC, 0x90, 0x00) for b in cur):
                    raise RuntimeError(f"Кейв {p['va']:#x} занят неожиданными байтами: {cur.hex()}")
            else:
                if cur != p["patch"] and cur != p["orig"]:
                    raise RuntimeError(f"Точка хука {p['va']:#x} содержит {cur.hex()}, ожидалось {p['orig'].hex()}")
            saved_origs.append({"off": off, "orig_hex": cur.hex()})

        if not already_patched:
            with open(bak_json, "w", encoding="utf-8") as bf:
                json.dump({"patches": saved_origs}, bf, indent=2)
            for p in patches:
                f.seek(_EBOOT_SEG_OFF + p["va"])
                f.write(p["patch"])
            f.flush()
    return 1


def restore_eboot(root_dir: str) -> int:
    bak_json = os.path.join(_backup_root(root_dir), "eboot", "eboot_orig.json")
    eb_path = os.path.join(root_dir, "game-UPDATE", "eboot.bin")
    if not os.path.exists(bak_json) or not os.path.exists(eb_path):
        return 0
    with open(bak_json, "r", encoding="utf-8") as bf:
        info = json.load(bf)
    with open(eb_path, "r+b") as f:
        if "patches" in info:
            for item in info["patches"]:
                f.seek(item["off"])
                f.write(bytes.fromhex(item["orig_hex"]))
        else:
            f.seek(info["hook_off"])
            f.write(bytes.fromhex(info["hook_orig"]))
            f.seek(info["cave_off"])
            f.write(bytes.fromhex(info["cave_orig"]))
        f.flush()
    return 1


# ---------------------------------------------------------------------------
# CLI Status / Orchestration
# ---------------------------------------------------------------------------

def print_status(root_dir: str) -> None:
    toc_path = _active_globals_toc(root_dir)
    is_patch, cas_idx, offset, size = resolve_chunk185_location(toc_path)
    cas_path = resolve_cas_path(is_patch, cas_idx, root_dir=root_dir)
    chunk = decompress_chunk185(cas_path, offset, size)
    bounds, fmaps, _ = _parse_t3db_layout(chunk)

    def _row_by_id(tn: str, id_fsn: str, target_id: int) -> dict:
        toff, _ = bounds[tn]
        hdr = struct.unpack_from("<10I", chunk, toff)
        rec_sz, cur_rec, num_f = hdr[2], (hdr[5] >> 16) & 0xFFFF, hdr[7]
        rbase = toff + 40 + num_f * 16
        fm = fmaps[tn]
        for ri in range(cur_rec):
            rec = chunk[rbase + ri * rec_sz:rbase + (ri + 1) * rec_sz]
            v = int.from_bytes(rec, "little")
            if _read_field(rec, v, fm[id_fsn]) == target_id:
                return {k: _read_field(rec, v, fi) for k, fi in fm.items()}
        return {}

    k = _row_by_id("kOtt", "vfEq", 22)
    s = _row_by_id("StEO", "vfEq", 22)
    print(f"Корневая папка игры: {root_dir}")
    print(f"Команда (kOtt[22]): teamname={k.get('AUsv')!r}, city={k.get('bhQD')!r}, abbr={k.get('xsnn')!r}, artabbr={k.get('rbPR')!r}, feprimary=#{k.get('XooE', 0):06X}")
    print(f"Арена   (StEO[22]): arenaname={s.get('bAFc')!r}, city={s.get('bhQD')!r}, crowdlight=#{s.get('VKwr', 0):06X}")
    bak_r = _backup_root(root_dir)
    for mod in ALL_MODULES:
        exists = os.path.isdir(os.path.join(bak_r, mod))
        print(f"  Бэкап [{mod}]: {'ДА' if exists else 'НЕТ'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Anchorage Kuznechiki (NHL 24 PC) Mod Installer")
    parser.add_argument("--install", action="store_true", help="Установить мод (с автоматическим созданием .orig бэкапов)")
    parser.add_argument("--restore", action="store_true", help="Откатить мод к исходной Arizona Coyotes")
    parser.add_argument("--status", action="store_true", help="Показать текущее состояние команды tid=22")
    parser.add_argument("--only", type=str, default="", help="Список модулей через запятую: ui_logos,ice_logos,db,arena,jerseys,eboot")
    parser.add_argument("--game-dir", type=str, default=DEFAULT_ROOT_DIR, help="Путь к корневой папке NHL24PC")
    args = parser.parse_args()

    root_dir = os.path.abspath(args.game_dir)
    modules = tuple(m.strip() for m in args.only.split(",") if m.strip()) if args.only else ALL_MODULES
    for m in modules:
        if m not in ALL_MODULES:
            raise ValueError(f"Неизвестный модуль: {m}. Доступны: {', '.join(ALL_MODULES)}")

    if args.status or (not args.install and not args.restore):
        print_status(root_dir)
        return

    if args.restore:
        if "eboot" in modules:
            print(f"[restore] eboot: {restore_eboot(root_dir)} патч")
        if "jerseys" in modules:
            print(f"[restore] jerseys: {restore_jerseys(root_dir)} слотов")
        if "arena" in modules:
            print(f"[restore] arena: {restore_arena(root_dir)} текстур")
        if "db" in modules:
            print(f"[restore] db: {restore_db(root_dir)} записей")
        if "ice_logos" in modules:
            print(f"[restore] ice_logos: {restore_ice_logos(root_dir)} текстур")
        if "ui_logos" in modules:
            print(f"[restore] ui_logos: {restore_ui_logos(root_dir)} UI-слотов t22")
        print("Откат завершён.")
        return

    if args.install:
        if "ui_logos" in modules:
            print(f"[install] ui_logos: {install_ui_logos(root_dir)} UI-слотов t22")
        if "ice_logos" in modules:
            print(f"[install] ice_logos: {install_ice_logos(root_dir)} текстур на льду/форме")
        if "db" in modules:
            print(f"[install] db: {install_db(root_dir)}")
        if "arena" in modules:
            print(f"[install] arena: {install_arena(root_dir)} текстур арены")
        if "jerseys" in modules:
            print(f"[install] jerseys: {install_jerseys(root_dir)} текстур экипировки")
        if "eboot" in modules:
            print(f"[install] eboot: {install_eboot(root_dir)} патч eboot.bin (tid=22 useCustomName)")
        print("Установка Anchorage Kuznechiki завершена.")


if __name__ == "__main__":
    main()
