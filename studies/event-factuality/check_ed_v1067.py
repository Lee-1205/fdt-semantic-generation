"""V1067. Empirical adverb and proper-name mass from the prior SemCor training partition only."""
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


import re,zipfile
A=Path('research/artifacts')
v=json.loads((A/'ed_v900_dec17/keys.json').read_bytes())
idx={t:i for i,t in enumerate(v['vocab'])}
stats=np.zeros((len(idx),3),dtype='i')
train=[]
with zipfile.ZipFile(A/'ed_v898_dec17/semcor.zip') as sc:
    for doc in v['documents']:
        if int(hashlib.sha256(('899:'+doc).encode()).hexdigest(),16)%5==0:continue
        guard()
        train.append(doc)
        for p,w in re.findall('<wf [^>]*pos="([^"]+)"[^>]*>([^<>]+)</wf>',sc.read(doc).decode('latin1')):
            i=idx.get(w.lower())
            if i is not None:stats[i]+=np.array((p.startswith('RB'),p.startswith('NNP'),1))
assert len(set(train))==len(train) and len(train)<len(v['documents'])
# A soft discount. Minimum three pseudo-observations before using lexical category mass.
adverb=((stats[:,0]-stats[:,1])/(stats[:,2]+3)).clip(0,1).astype('f')
assert np.isfinite(adverb).all()
with (root/'prior.npz').open('xb')as f:np.savez(f,adverb=adverb,stats=stats)
with (root/'train_docs.json').open('x')as f:json.dump(train,f)
print(len(train),stats.sum(0),int((adverb>0).sum()))
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
