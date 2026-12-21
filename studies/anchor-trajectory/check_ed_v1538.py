"""V1538. Independent realization and endpoint interventions. No prompts, indices, targets or evaluators."""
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
    assert free>105*2**30+3*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==154 and plan['solve_cap']==0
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

from tense_read_ed_v1515 import TenseReader
def emit(net,d,edge,path,stamp=True):
    i=np.arange(len(path))
    act=edge['perspective']
    changed={k:v.copy()for k,v in d.items()}
    changed['core'][:,3]=path[i,1-act]
    body=net.decode(changed,tick)
    tail=np.stack([edge['marker'],path[i,act],edge['time']],1)
    flat=tail.reshape(-1,241)
    tmp={k:np.zeros((len(flat),)+v.shape[1:],v.dtype)for k,v in d.items()}
    tmp['sub']=d['sub']
    words=np.array([r['head'][0] for r in net.decode(dict(tmp,core=np.stack([flat]+[np.zeros_like(flat)]*5,1)),tick)],object).reshape(-1,3)
    out=[]
    for j,s in enumerate(body):
        good=edge['active'][j] and s['text'] and all(words[j]) and tail[j,:,:192].any(1).all()
        out.append(' '.join([s['text']]+list(words[j,:3 if stamp else 2])) if good else None)
    return out

def test():
    net=TenseReader(read,load)
    d=dict(load(1537,'panel'))
    e=dict(load(1537,'edge'))
    p=e['path']
    normal=net.decode(d,tick)
    out={'normal':normal}
    for mode in ('full','swap','drop_source','drop_destination','drop_time'):
        z=p.copy()
        if mode=='swap':z=z[:,::-1]
        if mode=='drop_source':z[:,0]=0
        if mode=='drop_destination':z[:,1]=0
        out[mode]=emit(net,d,e,z,mode!='drop_time')
    record('output',out)
test()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
