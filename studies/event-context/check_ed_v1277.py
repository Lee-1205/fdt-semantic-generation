"""V1277. Four-place frozen prior. Document folds on EWT train only. Compare prep, joint and rotated control."""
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
    assert free>108*2**30+3*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==11 and plan['solve_cap']==11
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
import numpy as np
from collections import Counter
def samples(load,read,guard):
    rows=load(1144,'train')['target'];cl=read(1144,'classes')
    t=load(1113,'train');o=t['o'];tag=np.asarray(read(1094,'grammar')['tags'])[t['g']]
    words=read(1093,'train_words')
    assert np.array_equal(np.diff(o),list(map(len,words)))
    rel=np.asarray(cl['rel'])[rows[:,3]]
    pos=np.asarray(cl['pos'])[rows[:,4]]
    res=[]
    for i,(l,r)in enumerate(zip(o,o[1:])):
        if i%500==0:guard()
        for v in l+np.where(pos[l:r]=='VERB')[0]:
            objs=np.where((rows[l:r,2]==v-l)&(rel[l:r]=='obj'))[0]
            if len(objs)!=1:continue
            obj=l+objs[0];d=obj+1
            if v>=obj or d>=r or tag[d] not in ('IN','TO') or rel[d]!='case':continue
            h=l+rows[d,2]
            if h not in (d+1,d+2) or h>=r or tag[h]not in ('NN','NNP','NNPS','NNS','PRP'):continue
            if h==d+2 and (tag[d+1]!='DT' or rel[d+1]!='det' or rows[d+1,2]!=h-l):continue
            host=l+rows[h,2]
            if host not in (v,obj) or rel[h].split(':')[0] not in ('obl','nmod'):continue
            res.append([i,v,obj,d,h,1 if host==v else 2])
    return np.array(res,'i'),words,t['g']
from attachment_ed_v1277 import design,fit
from lexical_ed_v1166 import lookup
s,lines,tag=samples(load,read,guard)
assert s.shape==(1238,6)
doc=np.array(read(1093,'train_docs'))[s[:,0]]
fold=np.array([int(hashlib.sha256(v.encode()).hexdigest()[:8],16)%4 for v in doc])
tags=read(1094,'grammar');index={w:i for i,w in enumerate(read(1096,'roots'))}
P=lookup(lines,tag,tags,index,dict(load(1165,'codes')),load(1113,'bank')['B'],guard)
Y=3-2*s[:,-1];Q=P[s[:,1:5]]
perm=np.random.default_rng(1277).permutation(len(s))
result={};params={};OO={}
for key,X in design(Q.astype('d')).items():
    y=np.zeros(len(s))
    for j in range(4):
        v=fold==j
        assert not set(doc[v])&set(doc[~v])
        tick(solve=1)
        y[v]=X[v]@fit(X[~v],Y[~v])
    tick(solve=1);params[key]=fit(X,Y)
    OO[key]=y
    result[key]=dict(oof=int(((y>=0)==(Y>0)).sum()),d=X.shape[1])
    if key=='joint':
        tick(solve=1);params['control']=fit(X,Y[perm])
save('binding',**params)
save('fit_only',fold=fold,y=Y,sel=s,**OO)
record('report',dict(rows=len(Y),docs=len(set(doc)),verb=int((Y>0).sum()),results=result))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
