"""V1145. Only fixed morphology and numeric P,C and offsets exported to the role learner. Held labels absent. Supplementary vectors separately fenced for readout."""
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
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==3 and plan['solve_cap']==0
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

from event_ed_v1115 import states,language
from pool_ed_v1139 import family
B=load(1113,'bank')['B']
g=read(1094,'grammar');keys=read(1140,'keys')
idx={w:i for i,w in enumerate(keys)}
P=load(1140,'pool')['P']
summary={}
for name,i,k in [('fit',1113,'train'),('dev',1113,'dev'),('transfer',1121,'held'),('swap',1133,'positions')]:
    guard()
    z=dict(load(i,k))
    if name=='swap':
        X=z['X'];o=load(1133,'index')['o'];tags=X[:,192:241].argmax(1)
    else:
        X=language(states(z,B,guard));o=z['o'];tags=z['g']
    assert X.shape==(o[-1],337)and X.dtype==np.float32 and np.isfinite(X).all()
    save(name,X=X,o=o)
    if name=='fit':
        assert len(o)==10282
        continue
    words=read(1093,'dev_words')if name=='dev'else read(1121,'words')if name=='transfer'else read(1132,'words')
    assert np.array_equal(np.diff(o),list(map(len,words)))
    ids=np.array([idx.get(w,-1)for w in family(words,tags,g,guard)])
    empty=np.linalg.norm(X[:,:192],axis=1)<=1.e-6
    add=empty&(ids>=0)
    assert not ((~empty)&(ids>=0)).any()
    extra=np.zeros((len(tags),192),'f')
    extra[add]=P[ids[add]]
    # The separate expression channel is not available to the role network.
    save(name+'_extra',p=extra)
    ix=(load(1133,'index')['ix'] if name=='swap'else load(1129,name+'_role')['combined'])[:,1:]
    assert np.array_equal(X[ix],(load(1133,'vectors')['X']if name=='swap'else load(1129,name+'_output')['combined']))
    X[:,:192]+=extra
    assert np.array_equal(X[ix],load(1141,name)['normal'])
    summary[name]=[len(o)-1,len(X),int(add.sum()),int(np.diff(o).max())]
record('scope',summary)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=3,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
