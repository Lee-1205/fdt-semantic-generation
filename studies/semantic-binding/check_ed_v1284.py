"""V1284. Training only. Separate boundary reliability from attachment using contextual fuzzy coordinates."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from ed_memory_v576 import Watch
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
    watch.check()
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>108*2**30+4*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==29 and plan['solve_cap']==27
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

A=Path('research/artifacts')
def loc(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(loc(i,n+'.json').read_bytes())
def load(i,n):return np.load(loc(i,n+'.npz'),allow_pickle=False)
def save(n,**kw):
    guard()
    with (root/(n+'.npz')).open('xb')as f:np.savez(f,**kw)
def record(n,j):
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
from modifier_ed_v1284 import geometry,pack,design
from event_ed_v1115 import language,states
from lexical_ed_v1166 import lookup
from attachment_ed_v1277 import fit
z=dict(load(1113,'train'));o=z['o'];B=load(1113,'bank')['B'];g=read(1094,'grammar')
tag=z['g'];lines=read(1093,'train_words')
rows=load(1144,'train')['target'];cl=read(1144,'classes')
rel=np.asarray(cl['rel'])[rows[:,3]];pos=np.asarray(cl['pos'])[rows[:,4]]
# Use training arcs to identify which noun phrases actually belong to this event.
cand=[]
for i,(l,r) in enumerate(zip(o,o[1:])):
    if i%200==0:guard()
    for v in l+np.where(pos[l:r]=='VERB')[0]:
        objs=np.flatnonzero((rows[l:r,2]==v-l)&(rel[l:r]=='obj'))
        if len(objs)==1:cand.append((i,v,l+objs[0]))
sid,vs,objs=np.array(cand).T
ok,idx=geometry(tag,o,g,vs,objs,sid)
sid=sid[ok];idx=idx[ok];v,n,p,h=idx.T
gov=o[sid]+rows[h,2]
good=(rel[p]=='case')&(rows[p,2]+o[sid]==h)&((h==p+1)|((rel[p+1]=='det')&(rows[p+1,2]+o[sid]==h)))&np.isin(np.char.partition(rel[h],':')[:,0],['obl','nmod'])&((gov==v)|(gov==n))
label=np.where(good,np.where(gov==v,1,-1),0)
assert np.array_equal(idx[good],load(1277,'fit_only')['sel'][:,1:5])
assert len(v)==1736 and int(good.sum())==1238
index={w:i for i,w in enumerate(read(1096,'roots'))}
tick(2)
X=language(states(z,B,guard));X[:,:192]=lookup(lines,tag,g,index,dict(load(1165,'codes')),B,guard)
# Use the residual prior for the four sites; keep context measured before projecting.
data=pack(X,o,idx,sid)
D=design(data)
doc=np.array(read(1093,'train_docs'))[sid]
fold=np.array([int(hashlib.sha256(v.encode()).hexdigest()[:8],16)%4 for v in doc])
weights={};stats={};results={}
for k,x in D.items():
    subset=good if k in ('orient','rich') else np.ones(len(v),bool)
    target=label if k in ('orient','rich')else np.where(good,1,-1)
    y=np.zeros(len(v))
    for j in range(4):
        tr=subset&(fold!=j);test=subset&(fold==j)
        assert not set(doc[tr])&set(doc[test])
        tick(solve=1);y[test]=x[test]@fit(x[tr],target[tr])
    tick(solve=1);weights[k]=fit(x[subset],target[subset])
    results[k]=y
    stats[k]=dict(n=int(subset.sum()),hit=int((((y>=0)==(target>0))&subset).sum()),
        recall_pos=int(((y>=0)&(target>0)&subset).sum()),false_pos=int(((y>=0)&(target<0)&subset).sum()),
        accepted_weak=int(((y>.50)&subset).sum()),accepted_good=int(((y>.50)&(target>0)&subset).sum()))
assert np.allclose(weights['orient'],load(1277,'binding')['joint'],atol=2e-6)
for k in ('context','rich'):
    subset=good if k=='rich'else np.ones(len(v),bool)
    target=label if k=='rich' else np.where(good,1,-1)
    tick(solve=1);weights['cyclic_'+k]=fit(D[k][subset],np.roll(target[subset],1))
save('trained',**weights)
save('validation',idx=idx,sid=sid,labels=label,fold=fold,**results)
record('fit',dict(candidates=len(v),docs=len(set(doc)),arms=stats))

assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
