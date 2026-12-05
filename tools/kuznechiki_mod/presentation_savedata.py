"""Prepare whole EA SaveLoad files without dropping or overwriting other sections."""
import struct
from pathlib import Path
import savedata_sync as ss


def prepare_save_replacement(raw, save_path, decomp):
    index_path = Path(save_path).with_name('INDEX')
    entries = ss._parse_saveload_index(str(index_path))
    if not entries:
        parsed = ss._extract_lz4_t3db(raw)
        if not parsed:
            raise ValueError(f'No T3DB section: {save_path}')
        start = parsed[0]-17
        return raw[:start]+ss._compress_t3db_section(raw[start:],decomp), None
    sections = [ss._assemble_saveload_entry(raw,e) for e in entries]
    matches = [i for i,s in enumerate(sections) if ss._decompress_lz4_section(s)]
    if len(matches) != 1:
        raise ValueError(f'Ambiguous T3DB sections: {save_path}: {matches}')
    target = matches[0]
    original_sections = list(sections)
    sections[target] = ss._compress_t3db_section(sections[target],decomp)
    if ss._decompress_lz4_section(sections[target])[1] != decomp:
        raise ValueError('Save compression round-trip mismatch')
    output = bytearray(); index = bytearray(); spans = {}
    for i in sorted(range(len(entries)),key=lambda i:entries[i]['chunks'][0][0]):
        start = len(output);output.extend(sections[i]);spans[i]=(start,len(output))
    for i,e in enumerate(entries):
        start,end=spans[i]
        index.extend(e['raw_name']);index.extend(struct.pack('<6Q',1,end-start,start,end,0,0))
        if i != target and bytes(output[start:end]) != original_sections[i]:
            raise ValueError('Unrelated save section changed')
    return bytes(output), bytes(index)
