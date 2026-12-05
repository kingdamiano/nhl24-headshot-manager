"""Install Anchorage Kuznechiki extended arena/crowd/projection packs cleanly.

All multi-block streamed texture chunks (`powerring` scoreboard + `crowd` outfits/heads/flag)
automatically synchronize `mipOneOffset` and `mipTwoOffset` inside their 132-byte
`TextureResource` (`RES`) headers strictly in-place via `arena_toc_refs.sync_texture_res_mips`,
preventing Frostbite Kraken streaming deadlocks (loading hangs / missing Pause Menu UI).

Stages (`--only`, one stage per run):
  - `powerring`     : 8 base LED ring banners + `scoreboard_arizona_signs_color`
                      in `pkg04/cas_02.cas` + 2 Patch overrides (`powerring_0`, `powerring_7`)
                      in `game-UPDATE/Patch/.../pkg04/cas_03.cas`
  - `arena_extra`   : `cloth_tarp_arizona_02_color` + `scoreboard_metalpainted_arizona_color`
                      in `pkg04/cas_01.cas`
  - `crowd`         : 43 unique textures in `pkg02/cas_04.cas` (chairs, scarf, trainer
                      outfits, fan jerseys/hoodies/tshirts, fan hats/facepaint, foam props,
                      mascot flag, 8 fan signs) strictly in-place `< 1 GiB`
  - `ice_projection`: 2000x850 VP80 WebM on-ice intro projection (`movie_projection_arizona`)
                      in `pkg02/cas_07.cas@5424483`, strictly in-place (ZERO TOC changes)
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

MOD_DIR = os.path.dirname(os.path.abspath(__file__))
TOOLS_DIR = os.path.dirname(MOD_DIR)
DEFAULT_ROOT = os.path.dirname(TOOLS_DIR)
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import frostbite_tex as ft

ASSETS_DIR = os.path.join(MOD_DIR, "assets")
POWERRING_DIR = os.path.join(ASSETS_DIR, "powerring")
LOGO_PATH = os.path.join(ASSETS_DIR, "logo.png")


def _tocs(game_dir: str) -> list[str]:
    rels = [
        r"game\Data\Gen4b\contentlaunchsb.toc",
        r"game-UPDATE\Patch\Gen4b\contentlaunchsb.toc",
        r"game\Data\Gen4b\contentsb.toc",
        r"game-UPDATE\Patch\Gen4b\contentsb.toc",
        r"game\Data\Gen4b\worldssb.toc",
        r"game-UPDATE\Patch\Gen4b\worldssb.toc",
    ]
    return [os.path.join(game_dir, r) for r in rels if os.path.exists(os.path.join(game_dir, r))]


def _fit_strictly_inplace(im_rgba: Image.Image, w: int, h: int, fmt: int, orig_unc: int, max_sz: int, orig_raw: bytes):
    """Pack image <= max_sz strictly in-place (<1 GiB safe) using crisp NEAREST micro-step ladder."""
    tail_bytes = orig_raw[-6144:] if len(orig_raw) >= 6144 else orig_raw
    ladder = [
        (1.0, None),
        (1.0, 64),
        (1.0, 32),
        (0.5, None),
        (0.5, 48),
        (0.5, 32),
        (0.5, 24),
        (0.375, 32),
        (0.25, 32),
        (0.25, 24),
        (0.25, 16),
        (0.1875, 16),
        (0.125, 16),
    ]
    last_sz = 0
    for scale, q_colors in ladder:
        if scale == 1.0:
            small = im_rgba.resize((w, h), Image.Resampling.LANCZOS) if im_rgba.size != (w, h) else im_rgba
        else:
            sw, sh = max(4, int(round(w * scale))), max(4, int(round(h * scale)))
            small = im_rgba.resize((sw, sh), Image.Resampling.LANCZOS)
        if q_colors is not None:
            rgb = small.convert("RGB").quantize(colors=q_colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert("RGB")
            a_ch = small.split()[3]
            if fmt == 0x3D and scale <= 0.5:
                a_arr = np.asarray(a_ch)
                if np.any(a_arr < 250):
                    a_ch = Image.fromarray(np.where(a_arr >= 128, 255, 0).astype(np.uint8), "L")
            work = Image.merge("RGBA", (*rgb.split(), a_ch))
        else:
            work = small
        cur = work if scale == 1.0 else work.resize((w, h), Image.Resampling.NEAREST)
        swz = ft.build_swizzled_mipchain(cur, w, h, fmt, orig_unc, tail_bytes)
        packed, blk_sizes = ft.compress_kraken_blocks(swz)
        last_sz = len(packed)
        if last_sz <= max_sz:
            return packed, blk_sizes, (scale, q_colors)
    raise RuntimeError(f"Could not fit {w}x{h} (fmt=0x{fmt:02x}) into {max_sz}B (last={last_sz}B)")


def _patch_raw_chunk_inplace(
    cas_path: str,
    tocs: list[str],
    bak_dir: str,
    name: str,
    off: int,
    w: int,
    h: int,
    fmt: int,
    im_rgba: Image.Image,
) -> None:
    """Patch only typed references to the exact CAS, including streamed block tails and TextureResource mip offsets."""
    from arena_toc_refs import cas_identity, chunk_size, find_texture_res_headers, replace_chunk, sync_texture_res_mips
    # References can be duplicated across superbundles and the patch.
    game_root = str(Path(cas_path).resolve()).split(os.sep + 'game')[0]
    all_tocs = _tocs(game_root)
    cur_sz = chunk_size(cas_path, off, all_tocs)
    with open(cas_path, 'rb') as f:
        f.seek(off)
        old = f.read(cur_sz)
    raw, blocks = ft.unpack_kraken_chunk(old, 0, len(old))
    old_rels = []
    cur = 0
    for blk in blocks:
        old_rels.append(cur)
        cur += blk[1]
    res_entries = []
    if len(blocks) > 1:
        cid = cas_identity(cas_path)
        res_entries = find_texture_res_headers(game_root, all_tocs, [(cid, off, old_rels)]).get((cid, off), [])
    packed, sizes, cfg = _fit_strictly_inplace(im_rgba, w, h, fmt, len(raw), cur_sz, raw)
    edits = replace_chunk(cas_path, off, old, packed, sizes, all_tocs, bak_dir)
    res_cnt = 0
    if res_entries:
        new_rels = []
        cur = 0
        for bsz in sizes:
            new_rels.append(cur)
            cur += bsz
        res_cnt = sync_texture_res_mips(game_root, old_rels, new_rels, res_entries, all_tocs, bak_dir)
    print(f"[OK] {name}: {cur_sz}->{len(packed)} bytes, {edits} typed references, {res_cnt} RES synced, cfg={cfg}")


def install_powerring_and_jumbotron(game_dir: str, dry_run: bool = False) -> None:
    """Install Base & Patch powerring LED banners + scoreboard_arizona_signs_color."""
    pr_files = [os.path.join(POWERRING_DIR, f"kzk_pr_{i}.png") for i in range(7)] + [
        os.path.join(POWERRING_DIR, "kzk_pr_7_club.png"),
        os.path.join(POWERRING_DIR, "kzk_sb_0.png"),
    ]
    for p in pr_files:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing powerring asset: {p}")

    u_cas = os.path.join(game_dir, r"game-UPDATE\Patch\Gen4b\superbundlelayout\nhl_installpackage_04\cas_03.cas")
    u_toc = os.path.join(game_dir, r"game-UPDATE\Patch\Gen4b\worldssb.toc")
    g_cas = os.path.join(game_dir, r"game\Data\Gen4b\superbundlelayout\nhl_installpackage_04\cas_02.cas")
    g_toc = os.path.join(game_dir, r"game\Data\Gen4b\worldssb.toc")

    targets = [
        # (cas_path, [tocs], name, off, w, h, fmt, png_path)
        (u_cas, [u_toc], "patch_powerring_7", 8439041, 1024, 128, 0x37, os.path.join(POWERRING_DIR, "kzk_pr_7_club.png")),
        (u_cas, [u_toc], "patch_powerring_0", 8447345, 256, 1024, 0x37, os.path.join(POWERRING_DIR, "kzk_pr_0.png")),
        (g_cas, [g_toc, u_toc], "base_powerring_7", 284981646, 1024, 128, 0x37, os.path.join(POWERRING_DIR, "kzk_pr_7_club.png")),
        (g_cas, [g_toc, u_toc], "base_powerring_0", 284989950, 256, 1024, 0x37, os.path.join(POWERRING_DIR, "kzk_pr_0.png")),
        (g_cas, [g_toc, u_toc], "base_powerring_1", 285030245, 256, 1024, 0x37, os.path.join(POWERRING_DIR, "kzk_pr_1.png")),
        (g_cas, [g_toc, u_toc], "base_powerring_2", 285074709, 256, 1024, 0x37, os.path.join(POWERRING_DIR, "kzk_pr_2.png")),
        (g_cas, [g_toc, u_toc], "base_powerring_3", 285125353, 256, 1024, 0x37, os.path.join(POWERRING_DIR, "kzk_pr_3.png")),
        (g_cas, [g_toc, u_toc], "base_powerring_4", 285459504, 256, 1024, 0x37, os.path.join(POWERRING_DIR, "kzk_pr_4.png")),
        (g_cas, [g_toc, u_toc], "base_powerring_5", 285517700, 256, 1024, 0x37, os.path.join(POWERRING_DIR, "kzk_pr_5.png")),
        (g_cas, [g_toc, u_toc], "base_powerring_6", 480194277, 256, 1024, 0x37, os.path.join(POWERRING_DIR, "kzk_pr_6.png")),
        (g_cas, [g_toc, u_toc], "scoreboard_arizona_signs", 285174542, 1024, 2048, 0x37, os.path.join(POWERRING_DIR, "kzk_sb_0.png")),
    ]
    if dry_run:
        print(f"[dry-run] powerring: {len(targets)} chunks ready")
        return

    bak_dir = os.path.join(game_dir, r"user\mods_backup\kuznechiki_mod\patch_powerring")
    for cas_p, tocs, name, off, w, h, fmt, png_p in targets:
        im = Image.open(png_p).convert("RGBA")
        _patch_raw_chunk_inplace(cas_p, [t for t in tocs if os.path.exists(t)], bak_dir, name, off, w, h, fmt, im)


def _rgb_to_hsv_np(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    df = mx - mn
    h = np.zeros_like(mx)
    mask = df > 1e-6
    rm = mask & (mx == r)
    gm = mask & (mx == g) & ~rm
    bm = mask & ~rm & ~gm
    h[rm] = ((g[rm] - b[rm]) / df[rm]) % 6.0
    h[gm] = ((b[gm] - r[gm]) / df[gm]) + 2.0
    h[bm] = ((r[bm] - g[bm]) / df[bm]) + 4.0
    h = (h / 6.0) % 1.0
    s = np.where(mx > 1e-6, df / np.maximum(mx, 1e-6), 0.0)
    return h, s, mx


def _hsv_to_rgb_np(h, s, v):
    h6 = (h % 1.0) * 6.0
    i = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    r = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [v, q, p, p, t, v])
    g = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [t, v, v, q, p, p])
    b = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=-1)


def recolor_maroon_to_emerald(im_rgb: Image.Image, include_purple: bool = True, aggressive_red: bool = False) -> Image.Image:
    arr = np.asarray(im_rgb, dtype=np.float32) / 255.0
    h, s, v = _rgb_to_hsv_np(arr)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    if aggressive_red:
        is_maroon = ((h < 0.085) | (h > 0.87)) & (s > 0.14) & (v > 0.05) & (r > g + 0.03) & (r > b + 0.02)
    else:
        is_maroon = ((h < 0.062) | (h > 0.885)) & (s > 0.20) & (v > 0.06) & (r > g + 0.055) & (r > b + 0.035)
    is_purple = np.zeros_like(is_maroon)
    if include_purple:
        is_purple = (h >= 0.735) & (h <= 0.885) & (s > 0.22) & (v > 0.06) & (b > g + 0.04)
    m = is_maroon | is_purple
    h_new = np.where(m, 0.415, h)
    s_new = np.where(m, np.clip(s * 1.06, 0.0, 0.90), s)
    v_new = np.where(m, np.clip(v * 0.96, 0.0, 0.90), v)
    out = np.clip(_hsv_to_rgb_np(h_new, s_new, v_new) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGB")


def install_arena_extra(game_dir: str, dry_run: bool = False) -> None:
    """Replace cloth_tarp_arizona_02_color and scoreboard_metalpainted_arizona_color in pkg04/cas_01.cas."""
    if dry_run:
        print("[dry-run] arena_extra: cloth_tarp_arizona_02 + scoreboard_metalpainted_arizona ready")
        return
    cas01 = os.path.join(game_dir, r"game\Data\Gen4b\superbundlelayout\nhl_installpackage_04\cas_01.cas")
    tocs = [p for p in _tocs(game_dir) if "worldssb" in p or "contentsb" in p]
    bak_dir = os.path.join(game_dir, r"user\mods_backup\kuznechiki_mod\arena_tarp_scoreboard")
    logo = Image.open(LOGO_PATH).convert("RGBA")

    # 1. cloth_tarp_arizona_02_color (512x512, 0x36, @110058294)
    with open(cas01, "rb") as f:
        f.seek(110058294)
        raw_t = f.read(27001)
    rt, _ = ft.unpack_kraken_chunk(raw_t, 0, len(raw_t))
    orig_t = ft.decode_texture_rgba(rt, 512, 512, 0x36).convert("RGB")
    strip = np.asarray(orig_t, dtype=np.float32)[:56, :, :]
    bg = np.tile(strip, (10, 1, 1))[:512, :512, :]
    bg[..., 0] = np.clip(bg[..., 0] * 0.72, 0, 255)
    bg[..., 1] = np.clip(bg[..., 1] * 1.05 + 6, 0, 255)
    bg[..., 2] = np.clip(bg[..., 2] * 0.85, 0, 255)
    new_tarp = Image.fromarray(bg.astype(np.uint8), "RGB").convert("RGBA")
    new_tarp.alpha_composite(logo.resize((340, 340), Image.Resampling.LANCZOS), (86, 86))
    _patch_raw_chunk_inplace(cas01, tocs, bak_dir, "cloth_tarp_arizona_02", 110058294, 512, 512, 0x36, new_tarp)

    # 2. scoreboard_metalpainted_arizona_color (512x512, 0x37, @49331071)
    with open(cas01, "rb") as f:
        f.seek(49331071)
        raw_s = f.read(49779)
    rs, _ = ft.unpack_kraken_chunk(raw_s, 0, len(raw_s))
    orig_s = ft.decode_texture_rgba(rs, 512, 512, 0x37).convert("RGB")
    new_sb = recolor_maroon_to_emerald(orig_s, include_purple=True, aggressive_red=True).convert("RGBA")
    new_sb.paste(orig_s.crop((256, 132, 344, 254)).convert("RGBA"), (256, 132))
    dr = ImageDraw.Draw(new_sb)
    f_sm = ImageFont.truetype(r"C:\Windows\Fonts\impact.ttf", 22) if os.path.exists(r"C:\Windows\Fonts\impact.ttf") else ImageFont.load_default()
    dr.rectangle([256, 68, 390, 130], fill=(11, 98, 58, 255))
    dr.text((274, 86), "KUZNECHIKI", font=f_sm, fill=(245, 248, 245, 255))
    dr.rectangle([392, 68, 452, 256], fill=(11, 102, 60, 255))
    dr.rectangle([452, 68, 512, 256], fill=(10, 88, 52, 255))
    lg52 = logo.resize((52, 52), Image.Resampling.LANCZOS)
    new_sb.alpha_composite(lg52, (396, 135))
    new_sb.alpha_composite(lg52, (456, 135))
    for x1, y1, x2, y2 in [(262, 266, 392, 404), (390, 384, 511, 511)]:
        dr.rectangle([x1, y1, x2, y2], fill=(24, 30, 26, 255))
        sz_l = min(x2 - x1, y2 - y1) - 16
        new_sb.alpha_composite(logo.resize((sz_l, sz_l), Image.Resampling.LANCZOS), (x1 + (x2 - x1 - sz_l) // 2, y1 + (y2 - y1 - sz_l) // 2))
    _patch_raw_chunk_inplace(cas01, tocs, bak_dir, "scoreboard_metalpainted_arizona", 49331071, 512, 512, 0x37, new_sb)


def install_crowd_strictly_inplace(game_dir: str, dry_run: bool = False) -> None:
    """Scan and recolor all 43 unique Arizona chair/crowd/trainer/prop/sign slots strictly in-place (<1 GiB)."""
    cas04 = os.path.join(game_dir, r"game\Data\Gen4b\superbundlelayout\nhl_installpackage_02\cas_04.cas")
    if not os.path.exists(cas04):
        raise FileNotFoundError(cas04)
    buf = open(cas04, "rb").read()
    assets = sorted({
        m.group(0).decode("latin1")
        for m in re.finditer(rb"content/character/(?:crowd|bench|mascot)/[a-z0-9_/.-]*arizona[a-z0-9_/.-]*_color(?![a-z0-9_])", buf)
        if b"___" not in m.group(0) and b"_brt" not in m.group(0) and b"blueprint" not in m.group(0)
    })
    print(f"Discovered {len(assets)} Arizona crowd/chair/bench/mascot assets in pkg02/cas_04.cas")
    if dry_run:
        return

    all_tocs = _tocs(game_dir)
    bak_dir = os.path.join(game_dir, r"user\mods_backup\kuznechiki_mod\crowd_and_chairs")
    os.makedirs(bak_dir, exist_ok=True)
    logo = Image.open(LOGO_PATH).convert("RGBA")
    f_impact = lambda sz: ImageFont.truetype(r"C:\Windows\Fonts\impact.ttf", sz) if os.path.exists(r"C:\Windows\Fonts\impact.ttf") else ImageFont.load_default()

    SIGN_DESIGNS = {
        "default_0":          ((188, 160, 92),  (12, 24, 16),    (11, 108, 64),  "WE LOVE",       "KUZNECHIKI!"),
        "default_1":          ((238, 242, 236), (11, 98, 58),    (14, 22, 18),   "THE HOP",       "IS ON!"),
        "default_2":          ((11, 96, 56),    (245, 248, 245), (196, 168, 106),"ANCHORAGE",     "GO KUZNECHIKI!"),
        "default_3":          ((236, 240, 234), (14, 22, 18),    (11, 112, 68),  "FULL STRENGTH", "FEAR THE KZK!"),
        "playoffs_default_0": ((14, 22, 18),    (196, 168, 106), (245, 248, 245),"BRING THE CUP", "TO ANCHORAGE!"),
        "playoffs_default_1": ((11, 88, 52),    (245, 248, 245), (196, 168, 106),"PLAYOFF TIME",  "GO KUZNECHIKI!"),
        "playoffs_losing_0":  ((234, 238, 232), (11, 96, 56),    (14, 22, 18),   "NEVER GIVE UP", "KUZNECHIKI!"),
        "playoffs_losing_1":  ((238, 236, 228), (14, 22, 18),    (11, 104, 62),  "COMEBACK TIME", "LET'S GO KZK!"),
    }

    uniq = {}
    for ap in assets:
        try:
            res = ft.resolve_asset_textures(ap, r"superbundlelayout\nhl_installpackage_02\cas_04.cas", "contentlaunchsb.toc", None, "contentlaunchsb.toc", root_dir=game_dir)
        except Exception:
            continue
        for sl in res:
            if sl["fmt"] == 0x3F:
                continue
            k = (sl["cas_path"], sl["orig_full_off"], sl["orig_full_sz"])
            if k not in uniq:
                uniq[k] = sl

    from arena_toc_refs import cas_identity, find_texture_res_headers, replace_chunk, sync_texture_res_mips
    ordered_slots = sorted(uniq.values(), key=lambda x: x["asset_path"])
    cid04 = cas_identity(cas04)
    orig_rels_by_off: dict[int, list[int]] = {}
    multi_specs = []
    for sl in ordered_slots:
        with open(sl["cas_path"], "rb") as f:
            f.seek(sl["orig_full_off"])
            ob = f.read(sl["orig_full_sz"])
        _, ob_blks = ft.unpack_kraken_chunk(ob, 0, len(ob))
        rels = []
        cur = 0
        for blk in ob_blks:
            rels.append(cur)
            cur += blk[1]
        orig_rels_by_off[sl["orig_full_off"]] = rels
        if len(ob_blks) > 1:
            multi_specs.append((cid04, sl["orig_full_off"], rels))
    res_map = find_texture_res_headers(game_dir, all_tocs, multi_specs)

    for idx, sl in enumerate(ordered_slots, 1):
        bn = os.path.basename(sl["asset_path"])
        assert sl["orig_full_off"] < 0x40000000, f"{bn} off >= 1GiB!"
        # Always read the current allocation; historical backups are never input.
        with open(sl['cas_path'], 'rb') as f:
            f.seek(sl['orig_full_off'])
            orig_b = f.read(sl['orig_full_sz'])

        orig_raw, _ = ft.unpack_kraken_chunk(orig_b, 0, len(orig_b))
        orig_rgba = ft.decode_texture_rgba(orig_raw, sl["w"], sl["h"], sl["fmt"]).convert("RGBA")
        orig_rgb = orig_rgba.convert("RGB")

        if "crowd_chair_scarf" in bn:
            new_rgba = recolor_maroon_to_emerald(orig_rgb, True, True).convert("RGBA")
            ImageDraw.Draw(new_rgba).rectangle([216, 12, 272, 118], fill=(238, 240, 236, 255))
            new_rgba.alpha_composite(logo.resize((52, 52), Image.Resampling.LANCZOS), (218, 38))
        elif "crowd_chair_arizona_" in bn:
            cidx = int(bn.split("crowd_chair_arizona_")[1].split("_")[0])
            arr = np.asarray(orig_rgb, dtype=np.float32) / 255.0
            h, s, v = _rgb_to_hsv_np(arr)
            r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
            if cidx == 3:
                m = (b > r + 0.02) & (v > 0.14)
                h2 = np.where(m, 0.42, h); s2 = np.where(m, np.clip(s * 1.6 + 0.22, 0.0, 0.58), s); v2 = np.where(m, np.clip(v * 0.52, 0.0, 0.42), v)
            else:
                m = ((h < 0.09) | (h > 0.86)) & (s > 0.15) & (v > 0.05) & (r > g + 0.03)
                h2 = np.where(m, 0.415, h); s2 = np.where(m, np.clip(s * 1.05, 0.0, 0.88), s); v2 = np.where(m, np.clip(v * 0.92, 0.0, 0.82), v)
            new_rgba = Image.fromarray(np.clip(_hsv_to_rgb_np(h2, s2, v2) * 255 + 0.5, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
        elif "crowd_head_" in bn:
            arr_rgba = np.asarray(orig_rgba, dtype=np.uint8).copy()
            rgb = arr_rgba[..., :3].astype(np.float32) / 255.0
            h, s, v = _rgb_to_hsv_np(rgb)
            r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
            yy = np.arange(rgb.shape[0])[:, None]
            hat_r = ((yy >= 256) & (yy < 512)) | ((yy >= 768) & (yy < 1024))
            m = (hat_r & (((h < 0.075) | (h > 0.78)) & (s > 0.14) & (v > 0.05) & (r > g + 0.03))) | (
                (~hat_r) & (((h < 0.032) | (h > 0.93)) & (s > 0.46) & (v > 0.10) & (r > g + 0.16) & (r > b + 0.12))
            )
            arr_rgba[..., :3] = np.clip(_hsv_to_rgb_np(np.where(m, 0.415, h), np.where(m, np.clip(s * 1.05, 0, 0.88), s), np.where(m, np.clip(v * 0.94, 0, 0.88), v)) * 255 + 0.5, 0, 255).astype(np.uint8)
            new_rgba = Image.fromarray(arr_rgba, "RGBA")
        elif "mascot_flag_" in bn:
            new_rgba = Image.new("RGBA", (1024, 1024), (10, 22, 16, 255))
            dr = ImageDraw.Draw(new_rgba)
            dr.rectangle([0, 0, 1023, 84], fill=(11, 112, 68, 255))
            dr.rectangle([0, 940, 1023, 1023], fill=(11, 112, 68, 255))
            new_rgba.alpha_composite(logo.resize((640, 640), Image.Resampling.LANCZOS), (192, 192))
        elif "crowd_sign_arizona_nohotspot_" in bn:
            skey = bn.split("crowd_sign_arizona_nohotspot_")[1].replace("_color", "")
            bg, c1, c2, top_t, bot_t = SIGN_DESIGNS[skey]
            new_rgba = Image.new("RGBA", (512, 512), (*bg, 255))
            dr = ImageDraw.Draw(new_rgba)
            dr.rectangle([16, 16, 495, 495], outline=(*c2, 255), width=10)
            fb, fm = f_impact(54), f_impact(48)
            bb1 = dr.textbbox((0, 0), top_t, font=fb)
            dr.text(((512 - (bb1[2] - bb1[0])) // 2, 46), top_t, font=fb, fill=(*c1, 255))
            new_rgba.alpha_composite(logo.resize((210, 210), Image.Resampling.LANCZOS), (151, 146))
            bb2 = dr.textbbox((0, 0), bot_t, font=fm)
            dr.text(((512 - (bb2[2] - bb2[0])) // 2, 386), bot_t, font=fm, fill=(*c2, 255))
        elif sl["w"] == 512 and sl["h"] == 512 and "jersey" in bn:
            new_rgba = recolor_maroon_to_emerald(orig_rgb, True, True).convert("RGBA")
            med = tuple(int(x) for x in np.median(np.asarray(new_rgba)[285:318, 220:292, :3].reshape(-1, 3), axis=0))
            ImageDraw.Draw(new_rgba).rectangle([208, 332, 306, 424], fill=(*med, 255))
            new_rgba.alpha_composite(logo.resize((88, 88), Image.Resampling.LANCZOS), (212, 334))
        else:
            new_rgba = recolor_maroon_to_emerald(orig_rgb, True, "trainer" in bn or "hat" in bn or "prop" in bn).convert("RGBA")

        packed, blk_sizes, cfg = _fit_strictly_inplace(new_rgba, sl["w"], sl["h"], sl["fmt"], sl["unc_sum"], sl["orig_full_sz"], orig_raw)
        replace_chunk(sl['cas_path'], sl['orig_full_off'], orig_b, packed, blk_sizes, all_tocs, bak_dir)
        res_entries = res_map.get((cid04, sl["orig_full_off"]), [])
        res_cnt = 0
        if res_entries:
            new_rels = []
            cur = 0
            for bsz in blk_sizes:
                new_rels.append(cur)
                cur += bsz
            res_cnt = sync_texture_res_mips(game_dir, orig_rels_by_off[sl["orig_full_off"]], new_rels, res_entries, all_tocs, bak_dir)
        print(f"  [{idx}/{len(uniq)}] IN-PLACE {bn:50s} {sl['orig_full_sz']}->{len(packed)}B res={res_cnt} cfg={cfg}")


def install_ice_projection(game_dir: str, dry_run: bool = False) -> None:
    """Render and install custom 2000x850 VP80 WebM movie_projection_arizona strictly in-place in pkg02/cas_07.cas."""
    import cv2

    cas07 = os.path.join(game_dir, r"game\Data\Gen4b\superbundlelayout\nhl_installpackage_02\cas_07.cas")
    OFF, SZ, TARGET_WEBM = 5424483, 6709223, 6709015
    if dry_run:
        print(f"[dry-run] ice_projection: {cas07}@{OFF} ({SZ}B, VP80 2000x850)")
        return

    W, H, FPS, N_FRAMES, STEPS = 2000, 850, 29.97, 180, 60
    HOLD = N_FRAMES // STEPS
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx_c = np.maximum(np.abs(xx - (W - 1) * 0.5) - ((W - 1) * 0.5 - 265.0), 0.0)
    dy_c = np.maximum(np.abs(yy - (H - 1) * 0.5) - ((H - 1) * 0.5 - 265.0), 0.0)
    rink_mask = np.clip((265.0 - np.sqrt(dx_c * dx_c + dy_c * dy_c)) / 6.0, 0.0, 1.0)[..., None]

    logo_pil = Image.open(LOGO_PATH).convert("RGBA")
    logo_big = np.array(logo_pil.resize((520, 520), Image.Resampling.LANCZOS))
    logo_med = np.array(logo_pil.resize((210, 210), Image.Resampling.LANCZOS))
    txt_im = Image.new("RGBA", (1600, 140), (0, 0, 0, 0))
    td = ImageDraw.Draw(txt_im)
    f_lg = ImageFont.truetype(r"C:\Windows\Fonts\impact.ttf", 86) if os.path.exists(r"C:\Windows\Fonts\impact.ttf") else ImageFont.load_default()
    msg = "ANCHORAGE   KUZNECHIKI"
    bb = td.textbbox((0, 0), msg, font=f_lg)
    tx = (1600 - (bb[2] - bb[0])) // 2
    td.text((tx + 4, 24), msg, font=f_lg, fill=(196, 168, 106, 220))
    td.text((tx, 20), msg, font=f_lg, fill=(242, 250, 245, 255))
    txt_arr = np.array(txt_im)

    CIRCLES = [(312, 204), (312, 646), (1688, 204), (1688, 646)]
    CRAD = 148.0
    cdists = [np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) for cx, cy in CIRCLES]
    center_d = np.sqrt((xx - W * 0.5) ** 2 + (yy - H * 0.5) ** 2)

    def _blend(canvas, spr, cx, cy, scale=1.0, am=1.0):
        if scale != 1.0:
            spr = cv2.resize(spr, (max(4, int(spr.shape[1] * scale)), max(4, int(spr.shape[0] * scale))), interpolation=cv2.INTER_LINEAR)
        sh, sw = spr.shape[:2]
        x1, y1 = int(cx - sw // 2), int(cy - sh // 2)
        sx1, sy1 = max(0, -x1), max(0, -y1)
        dx1, dy1 = max(0, x1), max(0, y1)
        dx2, dy2 = min(W, x1 + sw), min(H, y1 + sh)
        if dx2 <= dx1 or dy2 <= dy1:
            return
        crop = spr[sy1:sy1 + (dy2 - dy1), sx1:sx1 + (dx2 - dx1)]
        a = (crop[..., 3:4].astype(np.float32) / 255.0) * am
        roi = canvas[dy1:dy2, dx1:dx2].astype(np.float32)
        canvas[dy1:dy2, dx1:dx2] = np.clip(roi * (1.0 - a) + crop[..., 2::-1].astype(np.float32) * a, 0, 255).astype(np.uint8)

    import tempfile
    with tempfile.TemporaryDirectory() as td_tmp:
        tmp_w = os.path.join(td_tmp, "proj.webm")
        wr = cv2.VideoWriter(tmp_w, cv2.VideoWriter_fourcc(*"VP80"), FPS, (W, H))
        for si in range(STEPS):
            ang = (si / float(STEPS)) * 2.0 * math.pi
            w1 = 0.5 + 0.5 * np.sin((xx * 0.006283185) + (yy * 0.004) - ang * 2.0)
            w2 = 0.5 + 0.5 * np.sin((xx * 0.009424778) - (yy * 0.005) + ang * 3.0)
            pulse = 0.5 + 0.5 * math.sin(ang * 4.0)
            gc = 26.0 + 98.0 * w1 + 32.0 * w2
            bc = 18.0 + 54.0 * w1 + 18.0 * w2
            rc = 10.0 + 14.0 * w1 + 38.0 * (w2 ** 3)
            rib = np.exp(-((np.sin((xx * 0.00314159) + (yy * 0.003) - ang)) ** 2) * 38.0)
            rc += 135.0 * rib; gc += 110.0 * rib; bc += 45.0 * rib
            halo = np.exp(-((center_d / (320.0 + 35.0 * pulse)) ** 2))
            gc += 95.0 * halo; bc += 58.0 * halo; rc += 22.0 * halo
            c_ring = np.exp(-(((center_d - (285.0 + 18.0 * math.sin(ang * 2.0))) / 14.0) ** 2))
            rc += 165.0 * c_ring; gc += 145.0 * c_ring; bc += 70.0 * c_ring
            for idx_c, cd in enumerate(cdists):
                inside = (cd < CRAD).astype(np.float32)
                ce = np.exp(-(((cd - CRAD) / 9.0) ** 2))
                ci = np.exp(-(((cd - CRAD * 0.72) / 6.0) ** 2)) * (0.4 + 0.6 * math.sin(ang * 2.0 + idx_c * 1.57))
                gc = gc * (1.0 - 0.35 * inside) + 120.0 * ce + 110.0 * ci
                rc = rc * (1.0 - 0.35 * inside) + 145.0 * ce + 130.0 * ci
                bc = bc * (1.0 - 0.35 * inside) + 55.0 * ce + 50.0 * ci
            fr = np.stack([np.clip(bc, 0, 255), np.clip(gc, 0, 255), np.clip(rc, 0, 255)], axis=-1).astype(np.uint8)
            for cx, cy in CIRCLES:
                _blend(fr, logo_med, cx, cy, 0.92, 0.92)
            _blend(fr, logo_big, W // 2, H // 2 - 20, 0.98, 0.98)
            _blend(fr, txt_arr, W // 2, H - 96, 0.82, 0.94)
            fr = np.clip(fr.astype(np.float32) * rink_mask, 0, 255).astype(np.uint8)
            for _ in range(HOLD):
                wr.write(fr)
        wr.release()
        webm_b = open(tmp_w, "rb").read()

    if len(webm_b) > TARGET_WEBM - 16:
        raise RuntimeError(f"Encoded WebM exceeds slot: {len(webm_b)} > {TARGET_WEBM}")
    v_len = (TARGET_WEBM - len(webm_b)) - 9
    padded = webm_b + b"\xec" + struct.pack(">Q", (1 << 56) | v_len) + (b"\x00" * v_len)
    cas_chk = bytearray()
    for p in range(0, len(padded), 262144):
        part = padded[p : p + 262144]
        cas_chk.extend(struct.pack(">IBBH", len(part), 0x00, 0x74, 0x0000))
        cas_chk.extend(part)
    assert len(cas_chk) == SZ

    bak_dir = os.path.join(game_dir, r"user\mods_backup\kuznechiki_mod\ice_projection")
    os.makedirs(bak_dir, exist_ok=True)
    bak_p = os.path.join(bak_dir, "movie_projection_arizona_cas07_5424483.bin")
    if not os.path.exists(bak_p):
        with open(cas07, "rb") as f:
            f.seek(OFF)
            open(bak_p, "wb").write(f.read(SZ))
    with open(cas07, "r+b") as f:
        f.seek(OFF)
        f.write(cas_chk)
        f.flush()
    print(f"  [OK] ice_projection: installed in-place at cas_07.cas@{OFF} ({SZ}B, webm={len(webm_b)}B)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Install Anchorage Kuznechiki extended arena/crowd/projection assets.")
    parser.add_argument("--game-dir", default=DEFAULT_ROOT, help="Path to NHL24PC directory")
    parser.add_argument("--only", default="powerring,arena_extra,crowd,ice_projection", help="Comma-separated stages")
    parser.add_argument("--dry-run", action="store_true", help="Check paths without modifying files")
    args = parser.parse_args()

    game_dir = os.path.abspath(args.game_dir)
    stages = [s.strip().lower() for s in args.only.split(',') if s.strip()]
    installers = {'powerring': install_powerring_and_jumbotron, 'arena_extra': install_arena_extra,
                  'crowd': install_crowd_strictly_inplace, 'ice_projection': install_ice_projection}
    if len(stages) != 1 or stages[0] not in installers:
        parser.error('Choose exactly one --only stage; verify in-game pause before the next stage.')
    stage = stages[0]
    if args.dry_run:
        installers[stage](game_dir, dry_run=True)
        return
    from kuznechiki_uniform_editor import ensure_game_closed
    from datetime import datetime
    import shutil, uuid
    ensure_game_closed()
    cas_files = {
        'powerring': ['game/Data/Gen4b/superbundlelayout/nhl_installpackage_04/cas_02.cas',
                      'game-UPDATE/Patch/Gen4b/superbundlelayout/nhl_installpackage_04/cas_03.cas'],
        'arena_extra': ['game/Data/Gen4b/superbundlelayout/nhl_installpackage_04/cas_01.cas'],
        'crowd': ['game/Data/Gen4b/superbundlelayout/nhl_installpackage_02/cas_04.cas',
                  'game-UPDATE/Patch/Gen4b/superbundlelayout/nhl_installpackage_02/cas_03.cas'],
        'ice_projection': ['game/Data/Gen4b/superbundlelayout/nhl_installpackage_02/cas_07.cas'],
    }
    root = Path(game_dir)
    backup = root/'user/mods_backup/kuznechiki_mod'/('part3_'+stage+'_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    files = [Path(p) for p in _tocs(game_dir)] + [root/p for p in cas_files[stage]]
    backup.mkdir(parents=True)
    for path in files:
        target = backup/path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path,target)
    manifest = {'stage':stage,'root':str(root),'files':[str(p.relative_to(root)) for p in files], 'status':'prepared'}
    journal=backup/'stage.json'
    journal.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f'FULL BACKUP: {backup}',flush=True)
    ensure_game_closed()
    try:
        installers[stage](game_dir)
        manifest['status']='installed-awaiting-game-check'
    except Exception:
        ensure_game_closed()
        for path in files:shutil.copy2(backup/path.relative_to(root),path)
        manifest['status']='rolled-back-after-error'
        raise
    finally:
        journal.write_text(json.dumps(manifest,indent=2),encoding='utf-8')



if __name__ == "__main__":
    main()
