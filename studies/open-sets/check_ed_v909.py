"""V909 English boundary isolation. No evaluation labels or saved answers."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from ed_memory_v576 import Watch
w=Watch();w.check(True)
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
    w.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==160 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

import torch
torch.set_num_threads(2)
from semantic_sets_v908 import Memberships
from scope_ed_v909 import partition,read_spans
r=Memberships('research/artifacts/ed_v908_dec17/membership.pt','ca657a12893f6fce5edc6191e662507a1d4b0dce246a3f81b244162905ad9d03')
term={r.vocab[s]for s in '.?!'}
a=np.load('research/artifacts/ed_v900_dec17/split.npz')
u=a['ids'];o=a['offsets'][32229:]
rows=[u[i:j]for i,j in zip(o,o[1:])]
sel=[i for i,x in enumerate(rows)if 5<=len(x)<=50 and x[-1] in term and not term.intersection(x[:-1])]
idx=np.random.default_rng(909).permutation(sel)[:4096]
seq=[rows[i] for i in idx]
pack=[np.concatenate(seq[j:j+2])for j in range(0,len(seq),2)]
calls=0
def predict(s):
    global calls
    batches=[]
    for y in read_spans(r,s,guard):
        calls+=1
        assert calls<=plan['max_calls']
        batches.append(y)
    return torch.cat(batches)
isolated=predict(seq)
joint=predict(pack)
stream=np.concatenate(seq)
scoped=predict(list(partition(stream,term)))
assert calls==160 and torch.equal(isolated,scoped)
def dump(k,p):
    with (root/k).open('xb')as f:np.savez(f,rows=idx,prob=p.numpy())
dump('single.npz',isolated);dump('joint.npz',joint);dump('scoped.npz',scoped)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=torch.cuda.is_initialized(),calls=calls,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
