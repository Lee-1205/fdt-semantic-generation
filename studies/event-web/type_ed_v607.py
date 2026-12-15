"""V607 typed quantity intervention. Encoder metadata never leaves the graph encoder."""
from graph_ed_v604 import TYPES,tree,Grammar
from text_ed_v598 import split,norm
from web_ed_v604 import extract,features,segment
from role_ed_v601 import Projection,rep
from order_ed_v605 import ClauseOrder
from collections import Counter
import re,torch,numpy as np
from decimal import Decimal
UNITS=('', '$','%','£','€')
def parse(x,meta):
    # Numeric concepts only. An opaque code, reference, telephone or unclassified string stays unknown.
    s=x.replace('\u2019',"'").replace('\u2018',"'")
    s=re.sub(r"(?i)(\w)(n't|'s|'ll|'d|'ve|'m|'re)\b",r'\1 \2',s)
    spans=list(re.finditer(r"(?i)n\'t\b|'(?:s|ll|d|ve|m|re)\b|\w+|[^\w\s]",s))
    assert [v[0]for v in spans]==split(x)
    char={spans[i-1].start():j for j,i in enumerate(meta['ids'])}
    valid={}
    for m in re.finditer(r"(?<![\w$£€%:+/\-])([$£€]?)(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(%?)(?![\w%:/\-]|[.,]\d)",s):
        unit,body,frac,pct=m.groups()
        if not m[0].isascii()and not unit:continue
        if unit and pct:continue
        if re.search(r"\d[.,:/\-]\s*$",s[:m.start()]) or re.search(r"[+−\-]\s*$",s[:m.start()]):continue
        if re.search(r"(?:\d\s|\d,\s)$",s[:m.start()]) or re.match(r"\s+\d",s[m.end():]):continue
        if not unit and not pct and not re.match(r"\s+[A-Za-z]{2,}\b",s[m.end():]):continue
        if re.search(r"(?:[+-]|[$£€]|(?:^|\W)(?:ticket|code|id|ref|account|phone|pin|zip|tel|number|password|serial|order|item|no\.?|fax|room|version|route|year|ext|extension|invoice|tracking|#))\s*[:#]?\s*$",s[:m.start()],re.I):continue
        if re.search(r"(?:https?://|www\.|@)\S*$",s[:m.start()],re.I):continue
        if re.search(r"[.,]\d*$",s[:m.start()]) or re.match(r"^\s*[-/]\s*\d",s[m.end():]):continue
        parts=[j for a,j in char.items()if m.start(2)<=a<m.end()]
        if not parts:continue
        digits=body.replace(',','')
        if not digits.isascii() or (frac and not frac.isascii()) or len(digits)>7 or digits!=str(int(digits)) or len(frac or '')>4:continue
        if not unit and not pct:
            if len(digits)>4 or not any(TYPES[meta['types'][j]]=='nummod' and meta['heads'][j] and meta['heads'][j]-1 not in parts and meta['pos'][meta['heads'][j]-1]in (1,2)for j in parts):continue
            if len(parts)>1 and not frac and ','not in body:continue
        coeff=int(digits+(frac or ''))
        power=len(frac or '')
        while power and coeff%10==0:coeff//=10;power-=1
        if not unit and not pct and (1900<=coeff<=2099) and not power:kind=4
        else:kind=1 if unit else 2 if pct else 3
        payload=(kind,coeff,power,UNITS.index(unit or pct))
        valid[tuple(parts)]=payload
    return valid

def number(code):
    kind,value,scale,unit=code
    assert 0<=scale<=4 and 0<=value<10**11 and kind in (1,2,3,4)
    s=format(Decimal(value).scaleb(-scale),'f')
    if kind==1:
        assert unit in (1,3,4)
        return UNITS[unit]+format(Decimal(value).scaleb(-scale),',f')
    if kind==2:
        assert unit==2
        return s+'%'
    assert unit==0
    return s

def masked(raw):
    x=np.frombuffer(raw,dtype=np.float32)
    if x.shape!=(64,) or not np.isfinite(x).all():raise ValueError('malformed numeric concept gate')
    return not x.any()

def typed(dev,ix,fx,ext,src):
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
        # Only contract connected number groups with a unique external head.
        for parts,code in vals.items():
            roots=[u for u in parts if h[u]-1 not in parts]
            if len(roots)!=1 or any(not masked(vec[u])for u in parts):continue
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

def ask_order(node,items):
    # Invert finite auxiliary and subject for direct questions. Avoid wh-subject inversion.
    if not node:return items
    kids=node[3]
    sub=[c for c in kids if TYPES[c[0]] in ('nsubj','nsubj:pass')]
    aux=[c for c in kids if TYPES[c[0]] in ('aux','aux:pass','cop') and c[2] not in ('been','being','have','be','to')]
    if len(sub)==1 and len(aux)==1 and sub[0][2] not in ('who','what','which') and not sub[0][3]:
        s=sub[0][2];a=aux[0][2]
        if items.count(s)==items.count(a)==1 and items.index(s)<items.index(a):
            items=list(items);items.remove(a);items.insert(items.index(s),a)
    return items

def recover(packets,projection,grammar):
    keys=set()
    def gather(n):
        if n[2][0]==0:keys.add(n[2][1])
        for c in n[3]:gather(c)
    for q,n in packets:
        if n:gather(n)
    word={}
    keys=sorted(keys)
    for k in range(0,len(keys),256):
        raw=keys[k:k+256]
        vf=np.frombuffer(b''.join(raw),dtype=np.float32).copy()
        h=torch.from_numpy(vf.reshape(-1,64))
        a,b=(rep(h)@projection.weight.T).topk(2,1)
        assert a.isfinite().all()
        for u,v,j in zip(raw,a.tolist(),b.tolist(),strict=True):
            word[u]=projection.words[j[0]] if v[0]>.975 and v[0]-v[1]>1e-5 else '?'
    def project(n):
        t,p,(kind,data),kids=n
        v=number(data) if kind else word[data]
        return t,p,v,tuple(sorted(project(c)for c in kids))
    rows=[]
    for q,packet in packets:
        n=project(packet) if packet else None
        base=Grammar.realize(grammar,(q,n)) if n else []
        text=ask_order(n,base)if q else grammar.realize((q,n))
        assert sorted(text)==sorted(base)
        rows.append(dict(question=q,graph=n,words=text,phrase=' '.join(text).replace(" n't","n't").replace(" '","'")))
    return rows
