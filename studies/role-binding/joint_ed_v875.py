"""V875. Learn ordered argument endpoints separately, compose cue and scope from paired training observations."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan["solve_cap"]==2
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
raw=np.load('runs/ed_v872_dec16/features.npz')
packet=torch.from_numpy(raw['packet'])
prior=np.load(a(874)/'pred.npz')
f=np.load(a(873)/'pred.npz')
off=prior['offsets']
assert len(labels)==1152 and off[1152]==18240 and off[-1]==75920
assert all('scoring' not in s for s in plan['files'])

solves=0
def fit(x,y,reg):
    global solves
    guard()
    solves+=1
    assert solves<=2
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
# Position-specific labels for the two noun roles, but no fixed distance or candidate whitelist.
target=torch.zeros((off[1152],2),dtype=torch.float64)
assignment=torch.zeros(1152,2,dtype=torch.float64)
for i,l in enumerate(labels):
    assert l['panel']=='A'
    target[off[i]+np.array(l['ns']),torch.arange(2)]=1
    assignment[i,l['ns'].index(l['referent'])]=1
def pack(x):
    p,c=x.split([128,256],dim=1)
    return torch.cat([F.normalize(p,dim=1),F.normalize(c,dim=1)],1)
def routing(key):
    # Joint features of two soft cue activations and a scope estimate. Never give gold cue identity.
    q=prior[key+'_slots'][:,1]+off[:-1]
    cue=torch.from_numpy(prior[key+'_tags'][q,1:3]).softmax(-1)
    change=torch.from_numpy(prior[key+'_scope'][:,0,None]).clamp(0,1)
    return torch.cat([cue*(1-change),cue*change],dim=1)
def learn():
    x=features(pack(packet[:off[1152]]),off[:1153])
    return {'role':fit(x,target,1.),'choose':fit(routing('full')[:1152],assignment,1.)}
model=learn()
assert solves==2
with (root/'model.pt').open('xb')as fp:torch.save(model,fp)
saved=torch.load(root/'model.pt',weights_only=True)
assert all(torch.equal(v,saved[k])for k,v in model.items())
del target,assignment,labels
def tag(weights):
    blocks=[]
    for b in range(0,len(off)-1,64):
        guard()
        loc=off[b:b+65]-off[b]
        blocks.append(features(pack(packet[off[b]:off[b]+loc[-1]]),loc)@weights['role'])
    return torch.cat(blocks).numpy()
scores=tag(saved)
assert np.array_equal(scores,tag(model))
traces=dict(offsets=off,scores=scores)
def link(scores,mode):
    # Exact maximum over i < j by a running prefix maximum. No length-specific prior.
    outputs=[]
    for r,(l,h)in enumerate(zip(off,off[1:])):
        val=scores[l:h].copy()
        q,z=prior['full_slots'][r,:2]
        val[[q,z]]=-1e6
        if mode=='shared':
            val[:]=prior['full_tags'][l:h,:1]
            val[[q,z]]=-1e6
        if mode=='reverse':val=val[:,::-1]
        ps=np.maximum.accumulate(val[:,0])
        merit=ps[:-1]+val[1:,1]
        if mode=='same':
            stops=f['bounds'];j=np.searchsorted(stops,l,side='right')
            for end in stops[j:]:
                if end>=h:break
                v=end-l
                ps[v:]=np.maximum.accumulate(val[v:,0])
                merit[v-1]=-1e6
                merit[v:]=ps[v:-1]+val[v+1:,1]
        if mode=='local':
            r0=np.full(len(val)-1,-1e6)
            for d in range(1,len(val)):
                r0[d-1:]=np.maximum(r0[d-1:],val[:-d,0]+val[d:,1]-np.log(d))
            merit=r0
        right=int(merit.argmax())+1
        first=val[:right,0].copy()
        if mode=='local':first-=np.log(right-np.arange(right))
        if mode=='same':
            begin=stops[np.searchsorted(stops,l+right,side='right')-1]-l
            first[:begin]=-1e6
        left=int(first.argmax())
        outputs.append([left,right])
    return np.array(outputs)
choice=(routing('full')@saved['choose']).numpy()
traces['choice']=choice
assert np.isfinite(choice).all()
for mode in ('ordered','shared','reverse','same','local'):
    guard()
    links=link(scores,mode)
    traces[mode+'_pair']=links
    dst=links[np.arange(len(links)),choice.argmax(1)]+off[:-1]
    v=prior['full_slots'][:,0]+off[:-1]
    active=f['valid'][dst]
    traces[mode+'_link']=np.stack([v,dst,active.astype(int)],1)
    for variant in ('usage','inverse','mixed'):
        ans=f['base'].copy()
        ans[v[active]]=f['prototypes'][(f[variant+'_margin'][dst[active]]<0).astype(int)]
        traces[mode+'_'+variant]=ans
assert all(sha(f)==v for f,v in plan['files'].items())
with (root/'pred.npz').open('xb')as fp:np.savez(fp,**traces)
guard()
assert not torch.cuda.is_initialized()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=solves,updates=0,pred=sha(root/'pred.npz'),model=sha(root/'model.pt'))))
print('CPU_PREFLIGHT_PASS')
