"""V1132. Create all matched active nominal head swaps on both web panels with identical predicted-target grammatical class required only during test selection. No filtering by results."""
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


A=Path('research/artifacts')
def loc(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(loc(i,n+'.json').read_bytes())
def load(i,n):return np.load(loc(i,n+'.npz'),allow_pickle=False)
def save(n,**kw):
    guard()
    with (root/(n+'.npz')).open('xb')as f:np.savez(f,**kw)
def record(n,j):
    with (root/(n+'.json')).open('x',encoding='utf-8')as f:json.dump(j,f,allow_nan=False,indent=1)

from mutate_ed_v1132 import mutation
parts=[];all_lines=[];expected=[]
for group,part in enumerate(['dev','train']):
    w=read(1093,'dev_words')if not group else read(1121,'words')
    d=read(1093,'dev_docs')if not group else read(1121,'docs')
    h,lab,edits=mutation(part,d,w,guard)
    assert len(h)==len(lab)==len(edits)
    for r,line in zip(h,edits):
        row=r.tolist()
        parts.append([group]+row)
        all_lines+= [w[row[0]],line]
blocked={tuple(x.lower()for x in line)for line in read(1093,'train_words')}
assert not any(tuple(x.lower()for x in line)in blocked for line in all_lines)
# Permute input rows independently. Only the scorer learns the match table.
order=np.random.default_rng(1132).permutation(len(all_lines))
save('score_only',record=np.asarray(parts),order=order)
record('words',[all_lines[i]for i in order])
record('scope',dict(pairs=len(parts),rows=len(all_lines),total=sum(map(len,all_lines))))

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
