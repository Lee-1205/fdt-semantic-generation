"""Open lexical forms for V604. Fixed-size fuzzy spelling features on otherwise unavailable
ordinary lexical nodes only. The realizer never receives strings from E, grapheme counts,
source positions, lexicon IDs, memory addresses or pointers. Not a semantic loss target.
"""
import torch,re,math
import numpy as np
from torch import nn
from torch.nn import functional as F
from text_ed_v598 import norm,split
from graph_ed_v604 import TYPES,tree
from role_ed_v601 import rep
from type_ed_v607 import parse,number,masked
from web_ed_v604 import extract
from partitive_ed_v608 import order,attach
ABC='abcdefghijklmnopqrstuvwxyz'
def inventory():
    # A two-letter articulatory inventory plus final single letter and the empty unit.
    return torch.tensor([(a,b)for a in range(27) for b in range(27) if a or not b])
def basis(bank):
    # Fixed random queries; a pair uses the sum of two position-specific letter embeddings.
    # Read the original 1024-fuzzy-anchor prior. Quantize only the mixture, not the addresses.
    rng=torch.Generator().manual_seed(70415)
    return torch.randn((2,27,32),generator=rng),F.normalize(bank.anchor,dim=1),bank.prior
def encode(pairs,weights):
    seed,anchors,values=weights
    q=F.normalize(seed[0,pairs[:,0]]+seed[1,pairs[:,1]],dim=1)
    a,k=(8*q@anchors.T).topk(8,1)
    mu=(a-2).sigmoid()
    z=F.normalize(((mu/mu.sum(1,keepdim=True)).unsqueeze(-1)*values[k]).sum(1),dim=1)
    assert torch.isfinite(z).all()
    return (z*127).round().to(torch.int8),k
class Spell(nn.Module):
    def __init__(self):
        super().__init__()
        self.read=nn.Sequential(nn.Linear(32,192),nn.LayerNorm(192),nn.GELU(),nn.Linear(192,192),nn.GELU(),nn.Linear(192,54))
    def forward(self,x):
        return self.read(x.float()/127.).view(-1,2,27)
def can_extend(x):
    return not re.search(r"(?i)https?://|www\.|@|[\\/_]|[A-Za-z]\d|\d[A-Za-z]|\b(?:pin|id|token|code|serial|tracking|login|identifier|phone|zip|email|userid|password|secret|passphrase|key|account|ref|reference|invoice|copy)\b",x)
def novel(t,vocab):
    return norm(t) not in vocab and bool(re.fullmatch('[a-z]{2,24}|[A-Z][a-z]{1,23}',t))
def inject(words,basis,charge):
    batch=torch.tensor([[ABC.index(c)+1 for c in t]+[0]*(24-len(t)) for t in words])
    charge('probe')
    z,_=encode(batch.view(-1,2),basis)
    return [r.numpy().tobytes() for r in z.view(len(words),12,32)]
def pack(dev,ix,fx,ext,src,allowed,weights,charge):
    packets,items=extract(dev,ix,fx,ext)
    z=dev.rows[ix,:ext[0].size(1)]
    v=torch.cat((dev.codes[z][:,:,:32],dev.values[ix,:z.size(1)]),2)*dev.safe[z][:,:,None]
    # Cache only within E; values cross the graph boundary as 384 signed bytes, even on one-unit forms.
    words=sorted({norm(t)for x in src if can_extend(x)for t in split(x)if novel(t,allowed)})
    code={}
    for j in range(0,len(words),128):
        g=words[j:j+128]
        code.update(zip(g,inject(g,weights,charge),strict=True))
    result=[]
    for i,(x,rec,packet)in enumerate(zip(src,items,packets,strict=True)):
        ids=rec['ids'];h=rec['heads'];rels=rec['types'];p=rec['pos']
        vec=[v[i,j-1].numpy().tobytes()for j in ids]
        assert (tree(h,rels,p,vec,packet[0])if ids else(packet[0],None))==packet
        ts=split(x);active=can_extend(x)
        enc=[(0,b,code[norm(ts[j-1])] if active and novel(ts[j-1],allowed)else b'') for j,b in zip(ids,vec)]
        drop=set()
        for parts,value in parse(x,rec).items():
            roots=[u for u in parts if h[u]-1 not in parts]
            if len(roots)!=1 or any(not masked(vec[u])for u in parts):continue
            k=roots[0]
            if any(h[j]-1 in parts and h[j]-1!=k for j in range(len(h)) if j not in parts):continue
            enc[k]=(1,value,b'');drop.update(set(parts)-{k})
            if h[k] and value[0] in (1,2) and p[h[k]-1]==6 and TYPES[rels[k]]=='nummod':
                rels[k]=TYPES.index('obj')
        keep=[j for j in range(len(ids))if j not in drop]
        remap={j+1:k+1 for k,j in enumerate(keep)};remap[0]=0
        q='?' in x
        result.append(tree([remap[h[j]]for j in keep],[rels[j]for j in keep],[p[j]for j in keep],[enc[j]for j in keep],q)if keep else(q,None))
    return result
def switch(root):
    # Swap two argument payloads before either lexical decoder runs. Edges, POS and children stay fixed.
    if not root:return
    r,p,v,c=root
    a=[z for z in c if TYPES[z[0]]=='nsubj']
    b=[z for z in c if TYPES[z[0]]=='obl' and any(TYPES[k[0]]=='case'for k in z[3])]
    if len(a)!=1 or len(b)!=1 or not a[0][2][2] or not b[0][2][2] or a[0][2]==b[0][2]:return
    def edit(z):
        return (z[0],z[1],b[0][2]if z is a[0]else a[0][2]if z is b[0]else z[2],z[3])
    return r,p,v,tuple(sorted(map(edit,c)))
def pronounce(z,head,charge):
    raw=np.frombuffer(b''.join(z),np.int8).copy().reshape(-1,32)
    charge('writer')
    logits=head(torch.from_numpy(raw))
    assert logits.isfinite().all()
    ids=logits.argmax(2).view(-1,24).tolist()
    result=[]
    for row in ids:
        end=next((i for i,k in enumerate(row)if not k),24)
        good=not any(row[end:]) and end>=2
        result.append(''.join(ABC[n-1] for n in row[:end])if good else '?')
    return result
def render_groups(groups,proj,grammar,head,charge):
    keys=set();forms=set()
    def collect(node):
        if not node:return
        k,v,s=node[2]
        if k==0:
            assert len(v)==256 and len(s)in (0,384)
            keys.add(v)
            if s:forms.add(s)
        for c in node[3]:collect(c)
    for g in groups.values():
        for q,root in g:collect(root)
    tab={};sp={}
    prior=F.normalize(proj.weight[:,:32],dim=1)
    keys=sorted(keys);forms=sorted(forms)
    for i in range(0,len(keys),256):
        charge('language');b=keys[i:i+256]
        x=torch.from_numpy(np.frombuffer(b''.join(b),np.float32).copy().reshape(-1,64))
        score,idx=(rep(x)@proj.weight.T).topk(2,1)
        distance=(F.normalize(x[:,:32],dim=1)-prior[idx[:,0]]).norm(dim=1)
        assert score.isfinite().all()and distance.isfinite().all()
        for u,(r,t),j,d in zip(b,score.tolist(),idx[:,0].tolist(),distance.tolist(),strict=True):
            tab[u]=proj.words[j] if r>.975 and r-t>1.e-5 and d<=1.e-4 else '?'
    for i in range(0,len(forms),256):
        z=forms[i:i+256];sp.update(zip(z,pronounce(z,head,charge),strict=True))
    def texts(q,n):
        def interpret(g):
            t,p,(k,v,s),children=g
            known=number(v) if k else tab[v]
            word=sp[s] if s else known
            kids=[interpret(c)for c in children]
            return tuple((t,p,item,tuple(sorted(c[j]for c in kids))) for j,item in enumerate([known,word]))
        def out(g):
            g=attach(g) if g else None
            w=order(grammar,q,g)
            return dict(question=q,words=w,graph=g,phrase=' '.join(w).replace(" n't","n't").replace(" '","'"))
        a,b=interpret(n) if n else (None,None)
        return dict(off=out(a),on=out(b))
    result={}
    for k,group in groups.items():
        rows=[]
        for j,(q,n) in enumerate(group):
            if not j%64:charge('control')
            rows.append(texts(q,n))
        result[k]=rows
    return result,dict(lexical_keys=len(keys),form_keys=len(forms))
