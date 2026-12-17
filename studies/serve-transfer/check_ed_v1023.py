"""V1023. Balance polarity within both verb forms, no held input."""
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

from contrast_ed_v1022 import mutate
from collections import Counter
def counterbalance(lines):
    assert len(lines)==8192
    out=[];hist=Counter()
    for j,s in enumerate(lines):
        # 16 occurrences of every topic/polarity/template/cue cell in broad.
        neg=' did not serve 'in s
        assert neg==bool(j//4%2)
        v=('never served','did not serve')if neg else ('served','did serve')
        choice=j//512%2
        out.append(mutate(s,v[choice]))
        hist[(j%4,j//8%4,j//32%16,choice,int(neg))]+=1
    assert len(hist)==1024 and set(hist.values())=={8} and len(set(out))==8192
    return out
for name in ('narrow','broad'):
    lines=json.loads(read(1017,name+'_text.json').read_bytes())
    src=counterbalance(lines)
    assert all(a.split(' that ')[0]==z.split(' that ')[0] for a,z in zip(lines,src))
    def parts(v):
        w=v.split()
        k=next(i for i,t in enumerate(w)if t in ('serve','served'))
        return w[:w.index('that')+2],int('not'in w or 'never'in w),w[k+1:]
    assert all(parts(a)==parts(z)for a,z in zip(lines,src))
    q=np.zeros((8192,22,388),'e')
    for a in range(0,8192,1024):
        guard()
        q[a:a+1024]=encode(src[a:a+1024],lookup,t,g,d,b,guard)
    assert np.array_equal(q[:12],encode(src[:12][::-1],lookup,t,g,d,b,guard)[::-1])
    with (root/(name+'.npy')).open('xb')as z:np.save(z,q)
    with (root/(name+'.json')).open('x')as z:json.dump(src,z)
    del q
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
