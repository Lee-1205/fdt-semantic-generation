"""V1059. Feature path has only raw input strings, frozen vocabulary and memory. No labels."""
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




from scope_inputs_ed_v1034 import encode
A=Path('research/artifacts')
def read(i,s):return (A/('ed_v%d_dec17'%i)/s)
def load(i,s):return dict(np.load(read(i,s+'.npz')))
lookup={q:i for i,q in enumerate(json.loads(read(900,'keys.json').read_bytes())['vocab'])}
t=load(998,'memory2489');g=load(942,'definition');d=load(1005,'domain');b=load(1008,'basis')

from data_ed_v779 import tokenizer
import torch
torch.set_num_threads(2)
codec=tokenizer()
T=np.load(read(1034,'bpe.npy'))
guard()
for name in ["fit","positive","upper","inner","reversed","newverbs","newsyntax","adverbs","plain"]:
    lines=json.loads(read(1058,name+'_text.json').read_bytes())
    n=8192 if name=='fit'else 256
    assert len(lines)==n
    q=np.zeros((n,40,516),'e')
    for i in range(0,n,384):
        guard()
        q[i:i+384]=encode(lines[i:i+384],lookup,t,g,d,b,guard,codec,T,width=40)
    assert np.array_equal(q[:10],encode(lines[:10][::-1],lookup,t,g,d,b,guard,codec,T,width=40)[::-1])
    with (root/(name+'.npy')).open('xb')as z:np.save(z,q)
    del q
assert not torch.cuda.is_initialized()
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
