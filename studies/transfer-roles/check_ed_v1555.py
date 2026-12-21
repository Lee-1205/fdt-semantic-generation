"""V1555. Source-blind clause realization, slot ablations, permutations and counterfactual changes."""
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
    assert free>105*2**30+6*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==125 and plan['solve_cap']==0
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

from role_output_ed_v1555 import Output
def run():
    d=Output(read,load);packet=dict(load(1554,'packet'))
    results={}
    for how in ('intact','swap','negative','erase_verb','erase_speaker','erase_name_source','erase_time','change_time','change_amount','remove_other','permute'):
        m={k:v.copy()for k,v in packet.items()}
        i=np.arange(len(m['valid']));r=m['roles'];flags=m['names'];style=m['style']
        if how=='swap':
            r[:,[3,4]]=r[:,[4,3]];flags[:,[3,4]]=flags[:,[4,3]]
        if how=='negative':style[:,2]^=1
        if how.startswith('erase_'):
            if how=='erase_name_source':r[flags]=0
            else:r[:,dict(erase_verb=5,erase_speaker=0,erase_time=8)[how]]=0
        if how in ('change_time','change_amount'):
            j=7 if how=='change_amount'else 8
            r[:,j]=np.roll(r[:,j],1,axis=0)
        if how=='remove_other':
            r[i,4-style[:,0]]=0
            style[style[:,1]==1,1]=0
        if how=='permute':
            order=np.random.default_rng(1555).permutation(len(i))
            m={k:v[order]for k,v in m.items()}
        result=d.decode(m,tick)
        results[how]=result if how!='permute' else [result[k] for k in np.argsort(order)]
    record('output',results)
run()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
