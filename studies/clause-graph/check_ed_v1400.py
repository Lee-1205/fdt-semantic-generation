"""V1400. Predict bidirectional attachment on all natural web sentences from the frozen event hypotheses."""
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
    assert free>105*2**30+8*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==8 and plan['solve_cap']==0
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
from pair_ed_v1399 import propose
from grammar_ed_v1187 import encode
from event_ed_v1115 import states
import torch
torch.set_num_threads(1);net=dict(load(1399,'model'))
g=read(1094,'grammar');index={w:i for i,w in enumerate(read(1096,'roots'))}
with load(1096,'model')as f:bank={k:f[k]for k in ('D','soft','counts','lex')}
for name,i,k in [('dev',1093,'dev_words'),('transfer',1121,'words')]:
    a=dict(load(1397,name+'_trusted_audit'));u=dict(load(1397,name+'_routing'));h=a['h'].copy()
    h[:,0]=u['rows'][h[:,0]]
    tick(2);z=encode(read(i,k),g,bank,index,guard,a['tags']);U=states(z,bank['D'],guard)
    assert np.array_equal(u['o'],U['o'])
    assert np.all(U['s'][h[:,1:]]==h[:,:1])
    tick(2);ids,F,front=propose(U,h,net['basis'],guard)
    logits=F@net['w'];assert np.isfinite(logits).all()
    chosen=[];taken=set();consumed=set()
    for j in np.argsort(-logits):
        if logits[j]<=0:break
        l,r,m=ids[j]
        if (l,r) in taken or m in consumed:continue
        chosen.append(j);taken.add((l,r));consumed.add(m)
    c=np.asarray(chosen,'i')
    save(name+'_edges',nodes=ids[c,:2],front=front[c],V=U['P'][ids[c,2]])
    save(name+'_audit',ids=ids,logit=logits,chosen=c)
assert not torch.cuda.is_initialized()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
