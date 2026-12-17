"""V1064. New mixed status chains plus a separated historical challenge and non-synthetic context fragments."""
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


from status_data_ed_v1058 import *
from data_ed_v779 import tokenizer
import zipfile,re
from collections import Counter
A=Path('research/artifacts')
def load(n,name):return json.loads((A/('ed_v%d_dec17'%n)/(name+'.json')).read_bytes())
rng=Random(892653)
enc=tokenizer()
texts=[];refs=[]
known={w['x']for w in load(1058,'training')}
prior=load(1058,'labels')
known.update(w['x']for rows in prior.values()for w in rows)
for name,n,c in [('mixed',1024,1),('chain',384,1),('role_transfer',8,36),('newverbs',2,88),('hard',2,100)]:
    guard()
    for _ in range(c):
        fs=facts(rng,True,n)
        if name=='role_transfer':
            for i in range(1,n):fs[i][1:3]=fs[i-1][2:0:-1]
        rows=[]
        for i,f in enumerate(fs):
            op=rng.randrange(1,10) if name in ('newverbs','hard') else rng.randrange(10)
            style=rng.choice([8,10])if name=='hard'else None
            extra=rng.choice(['later','quietly','finally','originally']) if op and name in ('hard','chain')else ''
            rows.append(sample(rng,f,op,held=name=='newverbs',extra=extra,mode=style))
        gaps=[rng.choice([', but ',' and ',', while ','; '] if name=='chain' else LINKS+[', whereas '])for j in range(n-1)]
        row=document(rows,gaps)
        line=row.pop('x')
        assert line not in known and line not in texts
        texts.append(line)
        refs.append(dict(group=name,**row,tokens=len(enc.encode_ordinary(line))))
def addold(x,name,ys,aux=None):
    texts.append(x)
    refs.append(dict(group=name,y=ys,aux=aux))
for nm in ('newsyntax','adverbs'):
    for row in prior[nm]:addold(row['x'],'old_'+nm,row['y'],row['aux'])
ops={'attempt':1,'plan':2,'promise':3,'want':4,'possibility':5,'neg_promise':3}
for line,v in zip(load(1053,'input'),load(1053,'labels')):
    if v['status']=='ambiguous':continue
    op=ops.get(v['mode'],0);neg=int(v['status']=='no'or v['mode']=='neg_promise')
    y=line if op else v[v['status']]
    addold(line,'old_open' if op else 'old_closed',[y],[[op,neg,2 if op else neg,2]])
vocab=load(900,'keys')
V=set(vocab['vocab'])
assert all(set(words(x.lower()))<=V for x in texts)
# Existing SemCor document split. Use an operator and a short unedited local neighborhood.
# Surface cue checks only. XML markup and multiword underscores removed. Never in training.
sc=zipfile.ZipFile(A/'ed_v898_dec17/semcor.zip')
weak=[];ctx=[];seen=set()
terms={p[1]:j for j,p in enumerate(OPS)if j}
for doc in vocab['documents']:
    if int(hashlib.sha256(('899:'+doc).encode()).hexdigest(),16)%5:continue
    guard()
    for si,s in enumerate(re.findall(r'<s\s[^>]+>(.*?)</s>',sc.read(doc).decode('latin1'),re.S)):
        txt=' '.join(re.findall(r'>([^<>]*)</(?:wf|punc)>',s)).replace('_',' ')
        w=words(txt.lower())
        for j,p in enumerate(w):
            if p not in terms:continue
            if p!='might' and w[j+1:j+2]!=['to']:continue
            if j+2>=len(w):continue
            left=max(0,j-5);right=min(len(w),j+9)
            piece=w[left:right]
            if not set(piece)<=V or len(piece)<6 or sum(t in terms for t in piece)>1:continue
            if not w[j+1+(p!='might')].isalpha():continue
            raw=' '.join(piece)
            if raw in seen:continue
            seen.add(raw);ctx.append(raw)
            weak.append(dict(doc=doc,id=si,position=j-left,op=terms[p],verb=w[j+1+(p!='might')]))
for k,z in [('input',texts),('labels',refs),('context',ctx),('weak',weak)]:
    with (root/(k+'.json')).open('x')as f:json.dump(z,f)
print('documents',len(texts),sum(len(x['y'])for x in refs),len(ctx),Counter(x['op']for x in weak))
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
