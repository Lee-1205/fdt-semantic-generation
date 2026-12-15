"""V611. Common governor contraction for currency only.
Keep precision, scale and sign policy under explicit control. No untyped digit channel.
"""
from graph_ed_v604 import TYPES,tree
from type_ed_v607 import masked,parse,number,features,Projection,ClauseOrder,segment
from web_ed_v604 import extract
from type_ed_v607 import recover
import torch

def shared(parts,code,heads,labels):
    if code[0]!=1 or len(parts)<2:return False
    first=parts[0]
    if not heads[first] or heads[first]-1 in parts:return False
    if not all(heads[j]==heads[first] and TYPES[labels[j]]=='nummod' for j in parts):return False
    return not any(i-1 in parts for i in heads)

def typed(dev,ix,fx,ext,src,allow):
    packets,items=extract(dev,ix,fx,ext)
    z=dev.rows[ix,:ext[0].size(1)]
    v=torch.cat((dev.codes[z][:,:,:32],dev.values[ix,:z.size(1)]),2)*dev.safe[z][:,:,None]
    result=[];stats=[]
    for i,(x,rec,packet)in enumerate(zip(src,items,packets,strict=True)):
        ids=rec['ids'];h=rec['heads'];rels=rec['types'];p=rec['pos']
        vec=[v[i,j-1].numpy().tobytes()for j in ids]
        assert (tree(h,rels,p,vec,packet[0])if ids else(packet[0],None))==packet
        vals=parse(x,rec);drop=set()
        blocks=[];data=[(0,b)for b in vec]
        # Merge one connected group or a money constituent with one shared governor.
        for parts,code in vals.items():
            roots=[u for u in parts if h[u]-1 not in parts]
            if any(not masked(vec[u])for u in parts):continue
            if len(roots)!=1 and not (allow and shared(parts,code,h,rels)):continue
            k=roots[0]
            if any(h[j]-1 in parts and h[j]-1!=k for j in range(len(h)) if j not in parts):continue
            data[k]=(1,code);drop.update(set(parts)-{k});blocks.append([k,parts,code])
        keep=[j for j in range(len(ids))if j not in drop]
        remap={j+1:k+1 for k,j in enumerate(keep)};remap[0]=0
        q='?' in x
        # Standalone typed amounts on lexical predicates act as complements,
        # never noun-internal premodifiers. Relation only, no ordering offset.
        for j,_,value in blocks:
            if h[j] and value[0] in (1,2) and p[h[j]-1]==6 and TYPES[rels[j]]=='nummod':
                rels[j]=TYPES.index('obj')
        enc=tree([remap[h[j]]for j in keep],[rels[j]for j in keep],[p[j]for j in keep],[data[j]for j in keep],q)if keep else(q,None)
        result.append(enc)
        stats.append(dict(blocks=blocks,orig_q=packet[0],count=len(keep)))
    return result,stats

