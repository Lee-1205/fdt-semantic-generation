"""Train-vocabulary membership test in latent space. Does not consult source strings or source indices."""
import numpy as np
import torch
from torch.nn import functional as F
from role_ed_v601 import rep
from type_ed_v607 import number
from partitive_ed_v608 import order,attach

def read_safe(groups,projection,grammar,charge):
    keys=set()
    def visit(t):
        if not t:return
        if t[2][0]==0:keys.add(t[2][1])
        for c in t[3]:visit(c)
    for group in groups.values():
        for _,root in group:visit(root)
    keys=sorted(keys)
    prior=F.normalize(projection.weight[:,:32],dim=1)
    table={}
    for i in range(0,len(keys),256):
        charge('language')
        subset=keys[i:i+256]
        raw=torch.from_numpy(np.frombuffer(b''.join(subset),np.float32).copy().reshape(-1,64))
        assert torch.isfinite(raw).all()
        val,idx=(rep(raw)@projection.weight.T).topk(2,1)
        aligned=prior[idx[:,0]]
        kp=F.normalize(raw[:,:32],dim=1)
        distance=(kp-aligned).norm(dim=1)
        assert val.isfinite().all() and distance.isfinite().all()
        for rawkey,(s,t),j,d in zip(subset,val.tolist(),idx[:,0].tolist(),distance.tolist(),strict=True):
            old=projection.words[j] if s>.975 and s-t>1e-5 else '?'
            table[rawkey]=(old,float(d),s,s-t)
    def decode(q,n):
        records=[]
        def visit(z):
            label,pos,(kind,b),kids=z
            if kind:old=new=number(b)
            else:
                old,d,s,gap=table[b]
                new=old if d<=1e-4 else '?'
                if old!='?':records.append([old,d,s,gap])
            sub=[visit(c)for c in kids]
            return tuple((label,pos,value,tuple(sorted(x[k]for x in sub)))for k,value in enumerate((old,new)))
        def surface(node):
            w=order(grammar,q,attach(node)if node else None)
            return dict(question=q,words=w,phrase=' '.join(w).replace(" n't","n't").replace(" '","'"))
        variants=visit(n) if n else (None,None)
        return dict(original=surface(variants[0]),filtered=surface(variants[1]),picked=records)
    result={}
    for k,rows in groups.items():
        result[k]=[]
        for j,(q,n) in enumerate(rows):
            if j%64==0:charge('control')
            result[k].append(decode(q,n))
    return result
