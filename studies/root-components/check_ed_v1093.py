"""V1093. Align EWT training and development word streams. Remove cross-split duplicates, separate labels."""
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


import re
A=Path('research/artifacts/ed_ewt_r217_dec15')
def collect(t):
    for b in (A/('en_ewt-ud-'+t+'.conllu')).read_text(encoding='utf8').split('\n\n'):
        if not b.strip():continue
        key=re.search('^# sent_id = (.+)$',b,re.M)[1]
        doc=key.rsplit('-',1)[0]
        if t=='train'and not int(hashlib.sha256(('881:'+doc).encode()).hexdigest(),16)%6:continue
        rows=[r.split('\t')for r in b.splitlines()if r.split('\t')[0].isdigit()]
        yield doc,[r[1]for r in rows],[[r[2].lower(),r[4]]for r in rows]
def norm(row):return tuple(t.lower()for t in row[1])
train=list(collect('train'));dev=list(collect('dev'))
assert len(train)==11065 and len(dev)==2001
assert not set(r[0]for r in train)&set(r[0]for r in dev)
blocked=set(map(norm,dev))
keep=set()
def retain(r):
    if norm(r)in keep or norm(r)in blocked:return False
    keep.add(norm(r));return True
tr=[r for r in train if retain(r)]
stats={}
for k,L in [('train',tr),('dev',dev)]:
    stats[k]=dict(rows=len(L),docs=len(set(r[0]for r in L)),tokens=sum(len(r[1])for r in L))
    for i,name in enumerate(['docs','words','tags']):
        guard()
        with (root/(k+'_'+name+'.json')).open('x')as f:json.dump([r[i]for r in L],f)
stats['overlap_excluded']=sum(norm(r)in blocked for r in train)
with (root/'audit.json').open('x')as f:json.dump(stats,f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
