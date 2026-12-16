"""V874. Train linear role and scope readers on frozen dual fuzzy packets. No keys for evaluation, no input IDs."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from ed_memory_v576 import Watch
w=Watch();w.check(True)
start=time.monotonic()
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as z:
        for b in iter(lambda:z.read(2**20),b''):h.update(b)
    return h.hexdigest()
p=argparse.ArgumentParser()
p.add_argument('--plan',required=True);p.add_argument('--output',required=True);p.add_argument('--preflight',action='store_true',required=True)
args=p.parse_args()
root=Path(args.output)
plan=json.loads(Path(args.plan).read_bytes())
def guard():
    w.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan["solve_cap"]==4
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
from torch.nn import functional as F
guard()
from collections import Counter,defaultdict
import itertools
read=lambda f:json.loads(Path(f).read_bytes())
def a(v):return Path('research/artifacts/ed_v%d_dec16'%v)
labels=read(a(871)/'supervision.json')
assert len(labels)==1152 and not any('scoring' in s for s in plan['files'])
raw=np.load('runs/ed_v872_dec16/features.npz')
f=np.load(a(873)/'pred.npz')
packet=torch.from_numpy(raw['packet'])
off=raw['offsets']
assert np.array_equal(off,f['offsets']) and off[1152]==18240 and off[-1]==75920
# Only use decoded output and margin streams after the referent has been fixed.
roles=torch.zeros((off[1152],4),dtype=torch.float64)
cue=[];exclude=[]
for i,row in enumerate(labels):
    l=off[i];ns=row['ns'];q=row['cue']
    assert ns[0]<ns[1] and row['referent']==ns[row['side']^row['excluded']]
    assert row['panel']=='A'
    roles[l+np.array(ns),0]=1
    roles[l+q,1+row['side']]=1
    roles[l+row['verb'],3]=1
    cue.append(l+q)
    exclude.append(row['excluded'])
assert roles.sum(0).tolist()==[2304,576,576,1152]
cue=torch.tensor(cue)
Y=torch.tensor(exclude,dtype=torch.float64)[:,None]
solves=0
def fit(x,y,reg):
    global solves
    guard()
    solves+=1
    assert solves<=4
    x=x.double()
    M=x.T@x
    M.diagonal().add_(reg)
    rhs=x.T@y
    ans=torch.linalg.solve(M,rhs)
    assert (M@ans-rhs).abs().max()<1e-7 and ans.isfinite().all()
    return ans.float()
def features(x,offsets):
    b=torch.tensor(np.repeat(np.arange(len(offsets)-1),np.diff(offsets)))
    l=torch.arange(len(x))
    def shift(k):
        j=(l+k).clamp(0,len(x)-1)
        return x[j]*((l+k==j)&(b==b[j]))[:,None]
    return torch.cat([x,shift(-1),shift(1),shift(-2),shift(2)],1)
def scope(x,offsets,indices):
    # Context immediately preceding the learned cue. All offsets share weights within each band.
    row=np.searchsorted(offsets,indices.numpy(),side='right')-1
    left=torch.tensor(offsets[row])
    def band(a,b):
        idx=indices[:,None]-torch.arange(a,b)[None,:]
        mask=idx>=left[:,None]
        return (x[idx.clamp_min(0)]*mask[:,:,None]).sum(1)/math.sqrt(b-a)
    return torch.cat([band(1,3),band(3,6),band(6,9)],1)
def packet_for(key,frozen):
    p,c=frozen.split([128,256],-1)
    p,c=F.normalize(p,dim=1),F.normalize(c,dim=1)
    if key=='kp':c=c*0
    if key=='kc':p=p*0
    return torch.cat([p,c],1)
def estimate(train):
    x=packet_for('full',train)
    centers=features(x,off[:1153])
    return dict(tag=fit(centers,roles,1.),cue_only=fit(x,roles,1.),
        scope=fit(scope(x,off[:1153],cue),Y,.5),close=fit(scope(x,off[:1153],cue)[:,:768],Y,.5))
mapping=estimate(packet[:off[1152]])
def predict(weights,key):
    joint=[];scores=[];token_scores=[]
    for i in range(0,len(off)-1,32):
        guard()
        offsets=off[i:i+33]-off[i]
        b=packet_for(key,packet[off[i]:off[i]+offsets[-1]])
        scores0=(b@weights['cue_only']) if key=='center'else (features(b,offsets)@weights['tag'])
        token_scores.append(scores0)
        batch=[]
        for l,r in zip(offsets[:-1],offsets[1:]):
            v=scores0[l:r]
            q=int(v[:,3].argmax())
            noun=v[:,0].clone()
            noun[q]=-torch.inf
            z=int(v[:,1:3].amax(1).argmax())
            noun[z]=-torch.inf
            ns=noun.topk(2).indices.sort().values
            side=int(v[z,1:3].argmax())
            batch.append([q,z,int(ns[0]),int(ns[1]),side])
        qv=torch.tensor(batch)
        a0=qv[:,1]+torch.from_numpy(offsets[:-1])
        window=scope(b,offsets,a0)
        u=window@weights['scope']
        v=window[:,:768]@weights['close']
        scores.append(torch.cat([u,v],1))
        joint.append(qv)
    rows=torch.cat(joint).numpy()
    vals=torch.cat(scores).numpy()
    token=torch.cat(token_scores).numpy()
    assert np.isfinite(vals).all() and np.isfinite(token).all()
    return rows,vals,token
with (root/'model.pt').open('xb')as fp:torch.save(mapping,fp)
other=torch.load(root/'model.pt',weights_only=True,map_location='cpu')
assert mapping.keys()==other.keys() and all(torch.equal(w,other[k]) for k,w in mapping.items())
results={'offsets':off}
for key in ('full','kp','kc','center'):
    rows,vals,tokens=predict(other,key)
    if key=='full':
        again=predict(mapping,key)
        assert all(np.array_equal(a1,a2)for a1,a2 in zip(again,(rows,vals,tokens)))
    results[key+'_slots']=rows
    results[key+'_scope']=vals
    results[key+'_tags']=tokens
del labels,roles,Y,packet,raw
base=f['base'];labels=f['prototypes']
for key in ('full','kp','kc','center','no_flip','short','supported','constrained'):
    source=key if key in ('kp','kc','center')else 'full'
    link=results[source+'_slots'].copy()
    val=results[source+'_scope']
    invert=(val[:,int(key=='short')]>.5) if key!='no_flip' else np.zeros(len(link),bool)
    if key in ('supported','constrained'):
        for i,(lo,hi) in enumerate(zip(off,off[1:])):
            ix=np.flatnonzero(f['valid'][lo:hi])
            if len(ix)==2:link[i,2:4]=ix
    side=link[:,4]^invert.astype(int)
    nn=link[np.arange(len(link)),2+side]+off[:-1]
    vv=link[:,0]+off[:-1]
    # No automatic change when evidence of a written episode is missing.
    active=f['valid'][nn] if key in ('supported','full','kc','kp','center','no_flip','short') else np.ones(len(nn),bool)
    results[key+'_link']=np.stack([vv,nn,active.astype(int)],1)
    for variant in ['usage','mixed','inverse']:
        ans=base.copy()
        ans[vv[active]]=labels[(f[variant+'_margin'][nn[active]]<0).astype(int)]
        results[key+'_'+variant]=ans
with (root/'pred.npz').open('xb')as fp:np.savez(fp,**results)
guard()
assert solves==4 and all(sha(f)==h for f,h in plan['files'].items())
assert not torch.cuda.is_initialized()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=solves,updates=0,rows=len(link),pred=sha(root/'pred.npz'),model=sha(root/'model.pt'))))
print('CPU_PREFLIGHT_PASS')
