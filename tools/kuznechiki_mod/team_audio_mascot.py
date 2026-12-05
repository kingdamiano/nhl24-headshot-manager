"""Copy verified Seattle audio and Dallas mascot fields; retain arena visuals."""
import struct

def patch_audio_mascot(buf, fallback=None, *, verify_crc=True):
    from install_kuznechiki import _parse_t3db_layout,_read_field,_update_int_fields
    from headshot_manager import _t3db_mpeg2_crc32
    bounds,maps,_=_parse_t3db_layout(buf,fallback_rlow=fallback)
    changed=[]
    for table in ('kOtt','StEO'):
        if table not in bounds:continue
        start,end=bounds[table];fm=maps[table];h=struct.unpack_from('<10I',buf,start);width,count,n=h[2],h[5]>>16,h[7];base=start+40+n*16
        rows={}
        for i in range(count):
            pos=base+i*width;b=bytes(buf[pos:pos+width]);v=int.from_bytes(b,'little');tid=_read_field(b,v,fm['vfEq']);rows[tid]=(pos,b,{k:_read_field(b,v,f) for k,f in fm.items()})
        if 22 not in rows:continue
        stored = struct.unpack_from('<I', buf, end)[0]
        if verify_crc and stored != _t3db_mpeg2_crc32(buf[start+40:end]):
            raise RuntimeError(f'{table}: input CRC mismatch')
        pos,b,target=rows[22];seattle=rows[31][2];dallas=rows[9][2]
        if table=='kOtt':
            if seattle['AUsv']!='Seattle Kraken' or dallas['AUsv']!='Dallas Stars':raise RuntimeError('Donor identities differ')
            fields={'psTs':seattle['psTs'],**{k:dallas[k] for k in ('NKvt','Jdyj','KYOi','QHqO','IwDk')}}
            if 'KRxJ' in fm:fields['KRxJ']=seattle['KRxJ']
            if target['rbPR'] != 'PHX':
                raise RuntimeError('Expected internal team key PHX; refusing to overwrite')
        else:
            if target['hDRl'] != 22:
                raise RuntimeError('Expected arena visual 22; refusing to overwrite')
            fields={k:seattle[k] for k in ('KRxJ','ouSN')}
        if all(target[k]==v for k,v in fields.items()):continue
        changed.append({'table':table,'rec_off':pos,'orig_hex':b.hex(),'updates':fields})
        val=_update_int_fields(int.from_bytes(b,'little'),fm,fields);buf[pos:pos+width]=val.to_bytes(width,'little')
        struct.pack_into('<I',buf,end,_t3db_mpeg2_crc32(buf[start+40:end]))
    return changed
