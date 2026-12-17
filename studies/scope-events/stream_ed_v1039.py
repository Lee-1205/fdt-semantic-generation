"""Read raw English in overlapping windows. Infer event count before independent decoding."""
import torch,re,numpy as np
from scope_inputs_ed_v1034 import encode
def windows(lines,features,net,charge,guard):
    # Distinct input views. Only the center carries a vote. Respect both document ends.
    splits=[]
    for j,txt in enumerate(lines):
        w=re.findall(r"[A-Za-z]+|[^\sA-Za-z]",txt)
        n=len(w)
        for b in range(0,n,12 if n>28 else n):
            a=max(0,min(b-8,n-28));e=min(n,b+(12 if n>28 else n))
            splits.append((j,' '.join(w[a:a+28]),slice(b-a,e-a)))
    bydoc=[[]for _ in lines]
    for i in range(0,len(splits),128):
        guard();tasks=splits[i:i+128]
        x=torch.from_numpy(features([s[1]for s in tasks])).float()
        charge('read')
        pad,u,lg,sc=net.read(x)
        assert torch.isfinite(sc).all()
        for idx,(j,_,sl)in enumerate(tasks):
            assert not pad[idx,sl].any()
            bydoc[j].append([z[idx,sl].clone()for z in (x,u,lg,sc)])
    return [[torch.cat(parts)for parts in zip(*rows)]for rows in bydoc]
def predict(sc):
    # A separator token belongs to the left segment as in training.
    k=sc.argmax(1)
    return torch.where(k[:-1]==7)[0].tolist()
def bindall(net,records,cuts,charge,guard):
    groups=[];doc=[0];stats=[]
    for rec,ix in zip(records,cuts):
        n=len(rec[0]);last=0
        for stop in ix+[n-1]:
            assert last<=stop<n
            groups.append([t[last:stop+1]for t in rec]);last=stop+1
        doc.append(len(groups))
    assert len(groups)<=5500
    z=[];marks=[]
    for i in range(0,len(groups),96):
        guard();batch=groups[i:i+96]
        assert max(len(f[0])for f in batch)<=256
        x,u,lg,sc=[torch.nn.utils.rnn.pad_sequence(t,batch_first=True,padding_value=(-1.e4 if j==3 else 0.))for j,t in enumerate(zip(*batch))]
        mask=(x[:,:,-128:].abs().sum(-1)>0).float()
        charge('bind')
        packet,diag=net.bind(x,u,lg,sc,mask[:,None,:],None)
        marks.append(diag[0].argmax(-1).squeeze(1))
        z.append(torch.cat([q.reshape(len(x),-1)for q in packet],1))
    vec=torch.cat(z)
    assert vec.shape==(len(groups),648) and vec.isfinite().all()
    return vec,torch.cat(marks),np.array(doc)
