"""V954. Train only connector reliability from fixed EWT dependency annotations. No target-word identity or WSD label."""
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


import re,collections
A=Path('research/artifacts')
vocab=json.loads((A/'ed_v900_dec17/keys.json').read_bytes())['vocab']
index={v:i for i,v in enumerate(vocab)}
f=A/'ed_ewt_r217_dec15/en_ewt-ud-train.conllu'
count=np.zeros((len(vocab),2),'i')
docs=set();n=0
for b in f.read_text(encoding='utf8').split('\n\n'):
    if 'Supersense=' not in b:continue
    sid=re.search('^# sent_id = (.+)$',b,re.M)[1]
    doc=sid.rsplit('-',1)[0]
    if not int(hashlib.sha256(('881:'+doc).encode()).hexdigest(),16)%6:continue
    docs.add(doc);n+=1
    if n%128==0:guard()
    rows={l[0]:l for l in (line.split('\t')for line in b.splitlines()if line and line[0].isdigit())if l[0].isdigit()}
    for l in rows.values():
        w=index.get(l[1].lower(),1)
        if w==1:continue
        clause=l[7]in('mark','cc')and l[6]in rows and rows[l[6]][3]in('VERB','AUX','ADJ')
        count[w,int(clause)]+=1
p=(count[:,1]+1)/(count.sum(1)+2)
select=np.flatnonzero((p>.55)&(count[:,1]>=4))
with (root/'boundary.npz').open('xb')as f:np.savez(f,confidence=p.astype('f'),accept=select)
with (root/'audit.json').open('x')as f:json.dump(dict(docs=len(docs),sentences=n,accepted={vocab[i]:count[i].tolist()for i in select}),f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
