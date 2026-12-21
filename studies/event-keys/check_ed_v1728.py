"""V1728. Ablate English doubled consonant recovery for numeric verb slots"""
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
    assert free>82*2**30+512*2**20+28*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==2000 and plan['solve_cap']==0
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
from double_ed_v1728 import Output
net=Output(read,load)
x=dict(load(1727,'packet'))
from analogy_ed_v1635 import Output as Before
prior=Before(read,load)
old,terms=prior.render(x,tick)
new,terms2=net.render(x,tick)
assert np.array_equal(terms,terms2)
record('before',old)
# Compare observed VBD / VBN forms when the matching doubled stem also occurs.
checked=0;new_slots=0;errors=0
for b,ex in net.exceptions.items():
    stem=b+b[-1]
    if set(ex)=={stem+'ed',stem+'ing'}:
        for t in ('VBD','VBN'):
            for _,form in net.rules[b,t]:
                checked+=1;errors+=int(form!=stem+'ed')
            if prior.form(b,t) is None and net.form(b,t):new_slots+=1
record('morph',dict(checked=checked,conflicts=errors,added=new_slots))
assert len(x['valid'])%7==0
N=len(x['valid'])//7;sl=slice(4*N,5*N)
answers={}
for mode in ('direct','canonical','negative','swap','drop_patient','drop_quantity','drop_time','drop_verb','drop_subject'):
    p={k:v.copy() if mode in ('canonical','direct') else v[sl].copy() for k,v in x.items()}
    if mode!='direct':p['style'][:,1]=0
    if mode=='negative':p['style'][:,2]^=1
    if mode=='swap':
        p['roles'][:,[3,6]]=p['roles'][:,[6,3]]
        p['valid']&=~p['scope'][:,1]&~p['required'][:,0]
    if mode=='drop_quantity':p['number'][:]=0
    elif mode.startswith('drop_'):p['roles'][:,dict(drop_patient=6,drop_time=8,drop_verb=5,drop_subject=3)[mode]]=0
    values,words=net.render(p,tick)
    if mode in ('drop_patient','drop_time','drop_subject','drop_verb'):assert not any(values)
    if mode=='drop_quantity':assert all(v is None for v,b in zip(values,p['required'][:,0]) if b)
    if mode=='canonical':record('terms',words[sl].tolist())
    answers[mode]=values
record('output',answers)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
