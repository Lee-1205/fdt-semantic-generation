"""V1018. Freeze source packets without scoring annotations."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


from report_inputs_ed_v1018 import encode
A=Path('research/artifacts')
def read(i,s):return (A/('ed_v%d_dec17'%i)/s)
def load(i,s):return dict(np.load(read(i,s+'.npz')))
lookup={q:i for i,q in enumerate(json.loads(read(900,'keys.json').read_bytes())['vocab'])}
t=load(998,'memory2489');g=load(942,'definition');d=load(1005,'domain');b=load(1008,'basis')
names=["narrow","broad","seen","names","clues","syntax","both","swap","neg","count","day","passive","sense"]
for name in names:
    lines=json.loads(read(1017,name+'_text.json').read_bytes())
    n=8192 if name in names[:2]else 512
    assert len(lines)==n
    q=np.zeros((n,22,388),'e')
    for a in range(0,n,1024):
        guard()
        q[a:a+1024]=encode(lines[a:a+1024],lookup,t,g,d,b,guard)
    assert np.array_equal(q[:12],encode(lines[:12][::-1],lookup,t,g,d,b,guard)[::-1])
    assert (np.count_nonzero(q[:,:,96:384])>0 and np.count_nonzero(q[:,:,384:])>0)
    with (root/(name+'.npy')).open('xb')as z:np.save(z,q)
    del q
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
