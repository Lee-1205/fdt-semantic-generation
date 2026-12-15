"""V612. Single syntactic token per accepted currency value.
Only bounded nonnegative currency values and units enter the numeric node.
"""
from type_ed_v607 import parse,typed,masked,features,Projection,ClauseOrder,segment,recover,number,UNITS
from text_ed_v598 import split
from graph_ed_v604 import TYPES,tree
import re

def atomize(s):
    """Associate a number with an encoder-local slot before syntax prediction."""
    parts=split(s)
    meta={'ids':[i for i,t in enumerate(parts,1) if any(c.isalnum()for c in t)]}
    n=len(meta['ids'])
    meta.update(types=[0]*n,heads=[0]*n,pos=[0]*n)
    groups=parse(s,meta)
    codes={};skip=set()
    for indices,c in groups.items():
        if c[0]!=1:continue
        actual=[meta['ids'][j]-1 for j in indices]
        start,end=actual[0],actual[-1]
        if start==0 or parts[start-1]!=UNITS[c[3]]:continue
        if any(t not in (',','.') and not t.isdecimal() for t in parts[start:end+1]):continue
        if start>1 and parts[start-2] in ('+','-','−','('):continue
        codes[start]=c
        skip.update(range(start+1,end+1))
    if not codes:return s,{}
    ids={};out=[];at=0
    for i,t in enumerate(parts):
        if i in skip:continue
        if i in codes:
            ids[at]=codes[i];out.append('1')
        else:out.append(t)
        at+=any(k.isalnum()for k in t)
    text=' '.join(out)
    assert split(text)==out
    return text,ids

def encode(dev,ix,fx,ext,normalized,values):
    packets,meta=typed(dev,ix,fx,ext,normalized)
    # Match the encoder-local IDs before canonical sorting.
    from web_ed_v604 import extract
    import torch
    _,items=extract(dev,ix,fx,ext)
    z=dev.rows[ix,:ext[0].size(1)]
    v=torch.cat((dev.codes[z][:,:,:32],dev.values[ix,:z.size(1)]),2)*dev.safe[z][:,:,None]
    dest=[]
    for i,(packet,rec,nums,audit) in enumerate(zip(packets,items,values,meta,strict=True)):
        if not nums:dest.append(packet);continue
        if any(k not in nums and len(parts)>1 for k,parts,code in audit['blocks']):
            raise ValueError("mixed multi-node numeric fields need joint contraction")
        ids=rec['ids'];heads=rec['heads'];rels=rec['types'];pos=rec['pos']
        vec=[v[i,j-1].numpy().tobytes() for j in ids]
        data=[(0,b)for b in vec]
        for k,code in nums.items():
            assert masked(vec[k]) and split(normalized[i])[ids[k]-1]=='1'
            data[k]=(1,code)
            if heads[k] and pos[heads[k]-1]==6 and TYPES[rels[k]]=='nummod':rels[k]=TYPES.index('obj')
        for k,parts,code in audit['blocks']:
            if k not in nums and len(parts)==1 and code[0]!=1:data[k]=(1,code)
        dest.append(tree(heads,rels,pos,data,packet[0]))
    return dest
