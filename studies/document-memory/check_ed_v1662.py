"""V1662. Predict each sentence subject from the same frozen grammar weights as the final clause."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from memory_ed_v1637 import Watch
watch=Watch();watch.check(True)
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
space=[]
def guard():
    sample=watch.check()
    assert sample['ram']>=8*2**30
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>82*2**30+512*2**20+46*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==60 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

A=Path('research/artifacts')
def loc(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(loc(i,n+'.json').read_bytes())
def load(i,n):return np.load(loc(i,n+'.npz'),allow_pickle=False)
def save(n,**kw):
    guard()
    assert sum(f.stat().st_size for f in root.rglob('*')if f.is_file())+sum(t.nbytes+2048 for t in kw.values())+2**18 < plan['output_mib']*2**20
    with (root/(n+'.npz')).open('xb')as f:np.savez_compressed(f,**kw)
def record(n,j):
    guard()
    assert sum(f.stat().st_size for f in root.rglob('*')if f.is_file())+len(json.dumps(j,allow_nan=False,indent=1).encode())+2**18 < plan['output_mib']*2**20
    with (root/(n+'.json')).open('x',encoding='utf-8')as f:json.dump(j,f,allow_nan=False,indent=1)

# Short workers wait for explicit identity capture before sampling data.
for _ in range(100):
    guard()
    status=json.loads((root/'cpu_preflight_owned/state.json').read_text(encoding='utf-8-sig'))
    if status.get('actual',{}).get('identity_verified') and status['actual']['ProcessId']==os.getpid():break
    time.sleep(.05)
else:raise RuntimeError('no verified identity')



calls=0;solves=0
def tick(n=1,solve=0):
    global calls,solves
    guard();calls+=n;solves+=solve
    assert calls<=plan['max_calls'] and solves<=plan['solve_cap']
from event_ed_v1115 import states,language
from model_ed_v1146 import Binding
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(1158)
torch.use_deterministic_algorithms(True)
f=Path('runs/ed_v1146_dec17/tree_1932.pt')
assert sha(f)=='f74d6c11f8e54a0b326bdb5386a2dbfd5e987e4347618507edb5eba43554b048'
state=torch.load(f,weights_only=True,map_location='cpu')
assert state['cursor']==1932 and state['arm']=='tree'
net=Binding('tree').eval().requires_grad_(False)
net.load_state_dict(state['model'],strict=True)


@torch.inference_mode()
def capture(name,z,mode='full'):
    tick()
    U=states(z,load(1113,'bank')['B'],guard)
    if mode=='no_context':U['C'][:]=0
    if mode=='no_prior':U['P'][:]=0
    X=language(U);o=U['o'];L=np.diff(o);N=len(X);J=np.r_[0,np.cumsum(L.astype('i8')**2)]
    assert L.max()<=200 and N==o[-1] and X.shape==(N,337)
    F=np.full((N,70),np.nan,'f2');A=np.full((J[-1],3),np.nan,'f2')
    hidden=np.empty((N,160),'f')
    order=L.argsort(kind='stable')
    for a in range(0,len(L),64):
        tick();i=order[a:a+64];n=max(int(L[i].max()),2);b=len(i)
        idx=o[i,None]+np.arange(n)
        m=idx<o[i+1,None];flat=idx[m]
        y=np.zeros((b,n,337),'f');y[m]=X[flat]
        e,r,h,d,pos=net(torch.from_numpy(y),torch.from_numpy(m))
        hidden[flat]=cached.pop().numpy()[m]
        h=h.softmax(-1);r=r.softmax(-1)
        t=torch.cat([e[:,:,None],h[:,:,:1],d.softmax(-1),pos.softmax(-1)],-1)
        F[flat]=t.numpy()[m]
        mn=m[:,:,None]&m[:,None,:]
        addr=J[i,None,None]+L[i,None,None]*np.arange(n)[None,:,None]+np.arange(n)
        A[addr[mn]]=torch.cat([h[:,:,1:,None],r.permute(0,2,3,1)],-1).numpy()[mn]
    assert np.isfinite(F).all() and np.isfinite(A).all() and np.allclose(F[:,2:53].astype('f').sum(1),1,atol=.001)
    save(name,hidden=hidden,o=o,g=z['g'],J=J,A=A,F=F)
    return dict(rows=len(L),tokens=N,pairs=int(J[-1]),batches=(len(L)+63)//64)
stats={}


from web_ed_v1113 import encode
from link_ed_v1463 import Evidence,design,route
from lexical_ed_v1166 import lookup
index={w:i for i,w in enumerate(read(1096,'roots'))}
g=read(1094,'grammar');q=dict(load(1096,'model'))
fit=dict(load(1463,'fit'));cls=read(1144,'classes')
docs=read(1661,'source');lines=[doc[-1] for doc in docs];tick()
z=encode(lines,g,q,index,guard)
cached=[]
hook=net.norm.register_forward_hook(lambda m,x,y:cached.append(y.detach().cpu()))
stats['panel']=capture('panel',z)
hook.remove()
assert not cached
a=Evidence(dict(np.load(root/'panel.npz',allow_pickle=False)),cls)
B=load(1113,'bank')['B'];U=states(z,B,guard);tick()
res=lookup(lines,z['g'],g,index,dict(load(1165,'codes')),B,guard)
save('states',P=U['P'],C=U['C'],res=res,o=z['o'],g=z['g'],p=z['p'],pw=z['pw'])

from read_ed_v1102 import embed,inputs
from morph_ed_v1094 import TARGET
zz=dict(z,mark=np.array([1+TARGET.index(g['tags'][j]) if g['tags'][j] in TARGET else 0 for j in z['g']]))
at=np.arange(len(z['g']));tick()
X=inputs(*embed(zz,at,at,B))
assert X.shape==(len(at),393)
# Keep the syntax pass on last sentences only, with one independently reset document per input.
whole=encode([s for d in docs for s in d],g,q,index,guard);tick()
doc=np.repeat(np.arange(len(docs)),list(map(len,docs)))
last=np.cumsum(list(map(len,docs)))-1
assert np.array_equal(np.diff(whole['o'])[last],np.diff(z['o']))
m=np.repeat(np.isin(np.arange(len(doc)),last),np.diff(whole['o']))
for key in ('g','p','pw','c','cw'):assert np.array_equal(whole[key][m],z[key])
# Deduplicate identical sentences numerically, no cross-document context in syntax.
off=whole['o']
rows=[tuple([whole[k][a:b].tobytes()for k in ('p','pw','c','cw','g')])for a,b in zip(off,off[1:])]
uniq={};idx=[];rev=[]
for i,row in enumerate(rows):
    if row not in uniq:uniq[row]=len(idx);idx.append(i)
    rev.append(uniq[row])
ticks=np.concatenate([np.arange(off[k],off[k+1])for k in idx])
mini={k:whole[k][ticks]for k in ('p','pw','c','cw','g')}
mini['o']=np.r_[0,np.diff(off)[idx].cumsum()]
hook=net.norm.register_forward_hook(lambda m,x,y:cached.append(y.detach().cpu()))
stats['all']=capture('all',mini)
hook.remove()
a=Evidence(dict(np.load(root/'all.npz',allow_pickle=False)),cls)
sub=np.array([a.rel['nsubj'][l:r].argmax()for l,r in zip(a.o,a.o[1:])])
save('subjects',who=off[:-1]+sub[rev],unique=np.array(idx),mapping=np.array(rev))
save('memory',doc=doc,last=last,**whole)
assert not torch.cuda.is_initialized() and all(torch.equal(v,state['model'][k])for k,v in net.state_dict().items())
record('report',stats)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
