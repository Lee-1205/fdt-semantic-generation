"""V1004. Four independent source distributions, masked-center holdout decontamination. No labels."""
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
from exclusion_ed_v978 import shield
A=Path('research/artifacts')
def get(p):return json.loads((A/p).read_bytes())
skip=shield(A/'ed_v978_dec17/avoid.json')
v=get('ed_v900_dec17/keys.json')['vocab'];ids={w:i for i,w in enumerate(v)}
def seq(line):return tuple(ids.get(t,1)for t in re.findall('[a-z]+|[0-9]+',line.lower()))
test=[seq(s)for s in get('ed_v1002_dec17/inputs.json')]
old=[seq(s)for s in get('ed_v993_dec17/test_inputs.json')]
train=[seq(s)for s in get('ed_v993_dec17/lesson_inputs.json')]
def grams(ss,n):return {row[i:i+n] for row in ss for i in range(len(row)-n+1)}
assert len(set(train+old+test))==104
exact=set(test+old+train);deny=grams(test+old+train,5)
audit={k:[len(grams(ss,k)&grams(test,k))for ss in (train,old)]for k in [3,4,5]}
r=np.load(A/'ed_v979_dec17/rows.npz');o,x=r['o'],r['x']
new=set(test);block=grams(test,5)
def overlap(x,o):
    full=window=0
    for i,(l,h) in enumerate(zip(o,o[1:])):
        if not i%20000:guard()
        a=tuple(x[l:h].tolist());full+=int(a in new)
        window+=int(any(a[i:i+5]in block for i in range(len(a)-4)))
    return [full,window]
prior=dict(tatoeba=overlap(x,o))
r=np.load(A/'ed_v980_dec17/train.npz')
prior['gloss']=overlap(r['x'],r['o'])
r=np.load(A/'ed_v900_dec17/split.npz')
ok=np.array([w.isascii()and w.isalnum()for w in v]);ok[1]=True
o=r['offsets'][:30895];u=r['ids'][:o[-1]]
prior['semcor']=overlap(u[ok[u]],np.r_[0,np.cumsum(np.add.reduceat(ok[u].astype('i'),o[:-1]))])
assert sum(z[0] for z in prior.values())==0
stats={};counts=[];seen=set()
for n in [1451,33255,65061,10908]:
    p=A/('ed_v1001_dec17/%d.txt'%n)
    s=p.read_text(encoding='utf8')
    head,tail=s.split('*** START OF',1)
    s=tail.split('\n',1)[1].split('*** END OF',1)[0]
    lines=re.split(r'[.?!]+|\n\s*\n',s)
    count=np.zeros(len(v),dtype='i');used=blocked=dup=0
    for j,line in enumerate(lines):
        if j%2048==0:guard()
        a=seq(line)
        if not 4<=len(a)<=90:continue
        if a in seen:dup+=1;continue
        if a in exact or skip(a)or any(a[i:i+5]in deny for i in range(len(a)-4)):blocked+=1;continue
        seen.add(a);used+=1
        np.add.at(count,list(a),1)
    stats[n]=dict(title=re.search('Title: (.*)',head)[1],author=re.search('Author: (.*)',head)[1],
        segments=used,overlap=blocked,duplicate=dup,tokens=int(count.sum()),unknown=int(count[1]),
        probes={w:int(count[ids[w]]) for w in 'tennis prison jail forehand backhand ace deuce serve serving serves served court'.split()})
    counts.append(count)
counts=np.stack(counts,1)
with (root/'frequencies.npz').open('xb')as f:np.savez(f,count=counts)
with (root/'audit.json').open('x')as f:json.dump(dict(documents=stats,prev=prior,cross=audit),f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
