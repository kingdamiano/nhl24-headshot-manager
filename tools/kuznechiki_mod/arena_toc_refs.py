"""Typed Manifest2019 TOC references, never byte-pattern replacements.
Format reference: FrostyToolsuite Manifest2019AssetLoader.LoadBundle (MIT).
https://github.com/FrostyToolsuite/FrostyToolsuite/blob/master/FrostySdk/Managers/Loaders/Manifest2019AssetLoader.cs
"""
import struct
from pathlib import Path

BASE = 0x22C

def references(data):
    h = struct.unpack_from('>16I', data, BASE)
    refs = {}
    def add(pos, identity, kind):
        if identity is None or pos + 8 > len(data):
            raise ValueError('Invalid TOC location')
        off, size = struct.unpack_from('>II', data, pos)
        value = (identity, off, size, kind)
        if pos in refs and refs[pos][:3] != value[:3]:
            raise ValueError('Conflicting TOC reference')
        refs[pos] = value
    for i in range(h[5]):
        idx = struct.unpack_from('>I', data, BASE+h[4]+20*i+16)[0]
        if idx == 0xffffffff:
            continue
        flag, idx = idx >> 24, idx & 0xffffff
        if flag != 1:
            raise ValueError(f'Unsupported chunk identity flag {flag}')
        pos = BASE+h[9]+4*idx
        identity = struct.unpack_from('>I',data,pos)[0]
        add(pos+4,identity,'chunk')
    for i in range(h[2]):
        _, size, off = struct.unpack_from('>IIQ', data, BASE+h[1]+16*i)
        if size == 0xffffffff:
            continue
        if size >> 30 != 1:
            raise ValueError('External bundle table is not supported')
        size &= 0x3fffffff
        start = BASE+off
        _, _, flags_off, count, data_off = struct.unpack_from('>5I',data,start)
        if flags_off+count != size or start+size > len(data):
            raise ValueError('Invalid bundle boundaries')
        cursor = start+data_off
        identity = None
        for flag in data[start+flags_off:start+flags_off+count]:
            if flag == 1:
                identity = struct.unpack_from('>I',data,cursor)[0];cursor += 4
            elif flag != 0:
                raise ValueError(f'Unsupported bundle identity flag {flag}')
            add(cursor,identity,'bundle')
            cursor += 8
        if cursor != start+flags_off:
            raise ValueError('Unexpected bundle data extent')
    return refs

def cas_identity(path):
    path = Path(path)
    pkg = int(path.parent.name.rsplit('_',1)[1])
    num = int(path.stem.rsplit('_',1)[1])
    patch = int('game-UPDATE' in path.parts)
    return (patch << 16) | (pkg << 8) | num

def chunk_size(cas_path, off, tocs):
    identity = cas_identity(cas_path)
    sizes = {size for path in tocs for _, (cid, pos, size, kind) in references(Path(path).read_bytes()).items()
             if cid == identity and pos == off}
    if len(sizes) != 1:
        raise ValueError(f'Ambiguous chunk size at {cas_path}@{off}: {sizes}')
    return sizes.pop()

def replace_chunk(cas_path, off, old, packed, block_sizes, tocs, backup):
    """Keep allocation; remap only typed references for this exact CAS and block tail."""
    import json,uuid
    import frostbite_tex as ft
    identity = cas_identity(cas_path)
    if off + len(old) >= 0x40000000 or len(packed) > len(old):
        raise ValueError('Replacement exceeds in-place allocation')
    _, old_blocks = ft.unpack_kraken_chunk(old,0,len(old))
    if len(old_blocks) != len(block_sizes):
        raise ValueError('Compressed block partition changed')
    tails = {}; old_rel = new_rel = 0
    for old_block,new_size in zip(old_blocks,block_sizes):
        tails[(off+old_rel,len(old)-old_rel)] = (off+new_rel,len(packed)-new_rel)
        old_rel += old_block[1];new_rel += new_size
    if old_rel != len(old) or new_rel != len(packed):
        raise ValueError('Chunk lengths disagree with block sizes')
    updates=[]
    for path in tocs:
        original=Path(path).read_bytes();changed=bytearray(original);edits=[]
        for pos,(cid,ref_off,ref_size,kind) in references(original).items():
            if cid != identity:continue
            if ref_off < off+len(old) and off < ref_off+ref_size:
                key=(ref_off,ref_size)
                if key not in tails:raise ValueError(f'Unexpected overlapping {kind}: {path}@{pos}: {key}')
                replacement=struct.pack('>II',*tails[key])
                if changed[pos:pos+8] != replacement:
                    edits.append({'pos':pos,'old':original[pos:pos+8].hex(),'new':replacement.hex(),'kind':kind})
                    changed[pos:pos+8]=replacement
        if edits:updates.append((Path(path),original,bytes(changed),edits))
    if not updates:raise ValueError('No references resolved for changed chunk')
    backup=Path(backup)/('typed_'+uuid.uuid4().hex[:12]);backup.mkdir(parents=True)
    (backup/'original.chunk').write_bytes(old)
    journal={'cas':str(Path(cas_path).resolve()),'offset':off,'size':len(old),'tocs':[]}
    for i,(path,original,_,edits) in enumerate(updates):
        name=f'{i}.toc';(backup/name).write_bytes(original)
        journal['tocs'].append({'path':str(path.resolve()),'backup':name,'edits':edits})
    (backup/'journal.json').write_text(json.dumps(journal,indent=2),encoding='utf-8')
    with open(cas_path,'rb') as f:f.seek(off);current=f.read(len(old))
    if current != old:raise ValueError('CAS changed while preparing replacement')
    try:
        with open(cas_path,'r+b') as f:f.seek(off);f.write(packed.ljust(len(old),b'\0'));f.flush()
        for path,original,changed,edits in updates:
            if path.read_bytes()!=original:raise ValueError('TOC changed during replacement')
            path.write_bytes(changed)
        with open(cas_path,'rb') as f:f.seek(off);readback=f.read(len(packed))
        if readback!=packed:raise ValueError('CAS readback mismatch')
        ft.unpack_kraken_chunk(readback,0,len(readback))
    except Exception:
        with open(cas_path,'r+b') as f:f.seek(off);f.write(old)
        for path,original,_,_ in updates:path.write_bytes(original)
        raise
    return sum(len(x[3]) for x in updates)


def cas_path(root, identity):
    """Resolve a Manifest2019 CAS identity back to its file path."""
    patch = (identity >> 16) & 0xFF
    pkg = (identity >> 8) & 0xFF
    num = identity & 0xFF
    base = Path(root) / (r"game-UPDATE\Patch\Gen4b" if patch else r"game\Data\Gen4b")
    return base / f"superbundlelayout/nhl_installpackage_{pkg:02d}/cas_{num:02d}.cas"


def compress_small_kraken(raw, max_sz):
    """Compress small (<256B) RES headers with Oodle Kraken matching EA's 8c06 stream."""
    import ctypes
    import frostbite_tex as ft
    import headshot_manager as hm

    class _OodleOpts(ctypes.Structure):
        _fields_ = [
            ("unused_was_verbosity", ctypes.c_uint32),
            ("minMatchLen", ctypes.c_int32),
            ("seekChunkReset", ctypes.c_int32),
            ("seekChunkLen", ctypes.c_int32),
            ("profile", ctypes.c_int32),
            ("dictionarySize", ctypes.c_int32),
            ("spaceSpeedTradeoffBytes", ctypes.c_int32),
            ("unused_was_maxHuffmansPerChunk", ctypes.c_int32),
            ("sendQuantumCRCs", ctypes.c_int32),
            ("maxLocalDictionarySize", ctypes.c_int32),
            ("makeLongRangeMatcher", ctypes.c_int32),
            ("matchTableSizeLog2", ctypes.c_int32),
            ("jobify", ctypes.c_int32),
            ("jobifyUserPtr", ctypes.c_void_p),
            ("farMatchMinLen", ctypes.c_int32),
            ("farMatchOffsetLog2", ctypes.c_int32),
            ("reserved", ctypes.c_uint32 * 4),
        ]

    oo = hm.oo
    oo.OodleLZ_CompressOptions_GetDefault.argtypes = [ctypes.c_int32, ctypes.c_int32]
    oo.OodleLZ_CompressOptions_GetDefault.restype = ctypes.POINTER(_OodleOpts)
    cbuf = ctypes.create_string_buffer(len(raw) * 2 + 64)
    best = None
    for lvl in (8, 9, 7):
        opt = _OodleOpts()
        ctypes.memmove(ctypes.byref(opt), oo.OodleLZ_CompressOptions_GetDefault(8, lvl), ctypes.sizeof(opt))
        for sstb in (1, 4, 16, 32, 64):
            opt.spaceSpeedTradeoffBytes = sstb
            r = oo.OodleLZ_Compress(8, raw, len(raw), cbuf, lvl, ctypes.byref(opt), None, None, None, None)
            if r > 0:
                blk = struct.pack(">IBBH", len(raw), 0x11, 0x70 | ((r >> 16) & 0x0F), r & 0xFFFF) + bytes(cbuf[:r])
                if best is None or len(blk) < len(best):
                    best = blk
    if best is None or len(best) > max_sz:
        raise ValueError(f"Small Kraken RES exceeds in-place slot: {len(best) if best else None} > {max_sz}")
    dec, _ = ft.unpack_kraken_chunk(best, 0, len(best))
    if dec != raw:
        raise ValueError("Small Kraken RES round-trip mismatch")
    return best


def find_texture_res_headers(root, tocs, chunk_specs):
    """Find every physical TextureResource (128/132B RES) matching chunk GUIDs across TOCs.

    chunk_specs: iterable of (chunk_cid, chunk_off, block_rel_offsets).
    Returns {(chunk_cid, chunk_off): [(res_cid, res_off, res_sz), ...]}.
    """
    import frostbite_tex as ft

    toc_bytes = {str(tp): Path(tp).read_bytes() for tp in tocs}
    guid_by_chunk = {}
    for data in toc_bytes.values():
        h = struct.unpack_from(">16I", data, BASE)
        for i in range(h[5]):
            guid = data[BASE + h[4] + 20 * i : BASE + h[4] + 20 * i + 16]
            idx = struct.unpack_from(">I", data, BASE + h[4] + 20 * i + 16)[0]
            if idx == 0xFFFFFFFF:
                continue
            pos = BASE + h[9] + 4 * (idx & 0xFFFFFF)
            cid, co, _ = struct.unpack_from(">III", data, pos)
            guid_by_chunk[(cid, co)] = guid

    target_by_grev = {}
    tail_keys = set()
    res_map = {}
    for cid, off, rels in chunk_specs:
        res_map[(cid, off)] = set()
        g = guid_by_chunk.get((cid, off))
        if g is None:
            continue
        target_by_grev[g[::-1]] = (cid, off)
        for rel in rels:
            tail_keys.add((cid, off + rel))

    if not target_by_grev:
        return {k: [] for k in res_map}

    handles = {}
    def _read(cid, off, sz):
        if cid not in handles:
            handles[cid] = open(cas_path(root, cid), "rb")
        f = handles[cid]
        f.seek(off)
        return f.read(sz)

    try:
        for data in toc_bytes.values():
            h = struct.unpack_from(">16I", data, BASE)
            for bi in range(h[2]):
                _, size, off = struct.unpack_from(">IIQ", data, BASE + h[1] + 16 * bi)
                if size == 0xFFFFFFFF:
                    continue
                start = BASE + off
                _, _, flags_off, count, data_off = struct.unpack_from(">5I", data, start)
                cursor = start + data_off
                cid = None
                items = []
                hit = False
                for flag in data[start + flags_off : start + flags_off + count]:
                    if flag == 1:
                        cid = struct.unpack_from(">I", data, cursor)[0]
                        cursor += 4
                    ioff, isz = struct.unpack_from(">II", data, cursor)
                    if (cid, ioff) in tail_keys:
                        hit = True
                    items.append((cid, ioff, isz))
                    cursor += 8
                if not hit:
                    continue
                for cid_i, ioff_i, isz_i in items[1:]:
                    if not (70 <= isz_i <= 180):
                        continue
                    try:
                        iraw, _ = ft.unpack_kraken_chunk(_read(cid_i, ioff_i, isz_i), 0, isz_i)
                    except Exception:
                        continue
                    if len(iraw) in (128, 132) and iraw[0x20:0x30] in target_by_grev:
                        res_map[target_by_grev[iraw[0x20:0x30]]].add((cid_i, ioff_i, isz_i))
    finally:
        for f in handles.values():
            f.close()

    return {k: sorted(v) for k, v in res_map.items()}


def sync_texture_res_mips(root, old_rels, new_rels, res_entries, tocs, backup):
    """Update mipOneOffset/mipTwoOffset inside TextureResource RES headers strictly in-place."""
    import frostbite_tex as ft

    updated = 0
    for rcid, roff, rsz in res_entries:
        rcas = str(cas_path(root, rcid))
        with open(rcas, "rb") as f:
            f.seek(roff)
            orig_res = f.read(rsz)
        iraw, _ = ft.unpack_kraken_chunk(orig_res, 0, len(orig_res))
        old_m1, old_m2 = struct.unpack_from("<II", iraw, 0)
        if old_m1 == 0 and old_m2 == 0:
            continue
        if old_m1 not in old_rels or old_m2 not in old_rels:
            raise ValueError(f"TextureResource mip offset not on block boundary at 0x{rcid:06x}@{roff}: {(old_m1, old_m2)} not in {old_rels}")
        new_m1 = new_rels[old_rels.index(old_m1)]
        new_m2 = new_rels[old_rels.index(old_m2)]
        if (new_m1, new_m2) == (old_m1, old_m2):
            continue
        mod = bytearray(iraw)
        struct.pack_into("<II", mod, 0, new_m1, new_m2)
        packed_res = compress_small_kraken(bytes(mod), rsz)
        replace_chunk(rcas, roff, orig_res, packed_res, [len(packed_res)], tocs, backup)
        updated += 1
    return updated
