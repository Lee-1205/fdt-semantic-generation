"""V1682. Use the train-only calibrated speaker readout on previously measured English document episodes."""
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
    assert free>82*2**30+512*2**20+90*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==120 and plan['solve_cap']==0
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

from role_ed_v1661 import run,METHODS
f=dict(load(1671,'memory'));q=load(1672,'inspect')
n=len(q['group']);M=dict(load(1642,'readout'));bank=dict(load(1571,'bank'))
prev=load(1672,'packet')
packet={k:v[:n].copy() for k,v in prev.items()}
from gate_ed_v1680 import speaker_memory
actors=speaker_memory(load,read,1671,tick)
save('attachment',positions=actors)
chosen,raw=run(f,q['pos'],q['group'],load(1113,'bank')['B'],M,bank,load(1594,'compiled')['gloss'],
    {k:load(1589,'prototype')[k]for k in ('pooled','pooled_center')},tick,actors[:,3])
save('inspect',**chosen)
save('terms',**raw)
variants=['original'];choices=[packet['roles'][:,6].copy()];valid=[packet['valid']]
for k in ('full','alternative'):
    for j,method in enumerate(METHODS):
        a=chosen[k][:,j];y=bank['out'][a].copy()
        y[a<0]=0
        choices.append(y);valid.append(packet['valid']&y.any(1));variants.append(k+'_'+method)
data={k:np.concatenate([v]*len(choices),axis=0) for k,v in packet.items()}
data['roles'][:,6]=np.concatenate(choices);data['valid']=np.concatenate(valid)
assert all(np.isfinite(a).all()for a in data.values())
save('packet',**data)
record('protocol',dict(methods=METHODS,variants=variants,n=n,syntax=int(packet['valid'].sum()),known=int((chosen['group']>=0).sum())))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
