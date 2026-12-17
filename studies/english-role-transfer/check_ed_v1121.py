"""V1121. English Web Treebank secondary transfer panel excluded from the current training and previous development documents. Two frozen passes. Read split and token fields only."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==2 and plan['solve_cap']==0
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

import re
from web_ed_v1113 import encode
# Prespecified transfer check only. Former V881 model selection documents, excluded by V1093.
def norm(w):return tuple(x.lower()for x in w)
docs=[];lines=[];seen=set()
for mode in ['train','dev']:
    docs+=read(1093,mode+'_docs');seen.update(norm(s)for s in read(1093,mode+'_words'))
blocked=set(docs);docs=[]
for block in Path('research/artifacts/ed_ewt_r217_dec15/en_ewt-ud-train.conllu').read_text(encoding='utf8').split('\n\n'):
    if not block.strip():continue
    name=re.search('^# sent_id = (.+)$',block,re.M)[1]
    doc=name.rsplit('-',1)[0]
    if int(hashlib.sha256(('881:'+doc).encode()).hexdigest(),16)%6:continue
    assert doc not in blocked
    # Drop every annotation at extraction. No syntax field exposed.
    words=[r.split('\t')[1] for r in block.splitlines()if r.split('\t')[0].isdigit()]
    if norm(words) in seen:continue
    seen.add(norm(words));docs.append(doc);lines.append(words)
g=read(1094,'grammar');q=dict(load(1096,'model'))
ind={w:i for i,w in enumerate(read(1096,'roots'))}
r=encode(lines,g,q,ind,guard)
check=encode(lines[:40],g,q,ind,guard)
for k in r:
    assert np.array_equal(r[k][:len(check[k])],check[k])
save('held',**r)
record('words',lines);record('docs',docs)
record('scope',dict(rows=len(lines),positions=len(r['g']),documents=len(set(docs))))

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=2,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
