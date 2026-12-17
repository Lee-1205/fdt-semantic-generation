"""V1046. Locked length extrapolation and joint sentence transfer on held names and nouns."""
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


from events_ed_v1033 import words,facts,realize,canonical,LINKS,Random
from data_ed_v779 import tokenizer
r=Random(488112)
enc=tokenizer()
train=json.loads(Path("research/artifacts/ed_v1033_dec17/training.json").read_bytes())
known=set(x['x']for x in train)
seen=set(v.lower()for x in train for f in x['f']for v in [f[1],f[2],f[4]])
inputs=[];gold=[];limits=[]
old=set(json.loads(Path("research/artifacts/ed_v1038_dec17/input.json").read_bytes()))
adverbs="quickly quietly finally simply immediately once always already also eventually suddenly directly recently happily successfully definitely initially later again instead clearly now often even sometimes soon".split()
from events_ed_v1033 import ACTIONS
def case(name,n,unseen=False,ext=False,linked=False):
    fs=facts(r,True,n)
    m=[r.randrange(6,10)if unseen else r.randrange(6)for f in fs]
    ops=[r.randrange(4 if ext else 8)for f in fs]
    if ext:m=[r.choice([0,1,2,5])for _ in fs]
    gaps=[r.choice([', whereas '] if unseen else LINKS[:2]+LINKS[3:]if linked else LINKS)for _ in range(n-1)]
    if name=='blend':
        m=[r.randrange(10)for f in fs]
        gaps=[r.choice(LINKS+[', whereas '])for _ in range(n-1)]
    parts=[];cuts=[];pos=0
    for i,(f,mode,t) in enumerate(zip(fs,m,ops)):
        assert not seen.intersection([f[1].lower(),f[2].lower(),f[4]])
        gap=gaps[i-1]if i else ''
        if i:cuts.append(pos)
        frag=realize(f,mode,t,ext)
        if name=='controls':
            d,a,b,c,o,j,neg=f
            op=adverbs[(len(inputs)//2)%len(adverbs)]
            f[-1]=int((len(inputs)+i)%2==1)
            vp=('did not '+op+' '+ACTIONS[j][0] if f[-1]else op+' '+ACTIONS[j][1])
            frag=f'on {d}, {a} {vp} {b} {c} {o}'
            ops[i]=op;m[i]=0
        if not i or gap=='. ':frag=frag[0].upper()+frag[1:]
        parts.append(gap+frag);pos+=len(words(parts[-1]))
    x=''.join(parts)+'.'
    assert x not in known and pos+1==len(words(x)) and x not in inputs and x not in old
    inputs.append(x)
    gold.append(dict(group=name,y=list(map(canonical,fs)),cut=cuts,mode=m,op=ops,frames=fs,
        words=pos+1,length=len(x.encode()),tokens=len(enc.encode_ordinary(x))))
for key,k,n in [('long',1,1200),('chained',1,600),('blend',4,128),('unseen',160,2),('operators',160,2),('controls',156,2)]:
    guard()
    for _ in range(k):case(key,n,key=='unseen',key=='operators',key=='chained')
    limits.append([key,k,n,max(p['words']for p in gold[-k:]),max(p['tokens']for p in gold[-k:]),max(p['length']for p in gold[-k:])])
assert all(len(g['cut'])+1==len(g['y'])for g in gold)
# Repeat one previously observed development failure to check the repair. Never aggregate it with new documents.
inputs.append('Jimmy on Friday was able to show Ted eight baskets, whereas Oscar on Wednesday did send Carl six vegetables.')
assert inputs[-1]in old
gold.append(dict(group='diagnostic',y=['On Friday, Jimmy showed Ted eight baskets.','On Wednesday, Oscar sent Carl six vegetables.'],cut=[10],mode=[8,8],op=[6,1],frames=[['Friday','Jimmy','Ted','eight','baskets',4,0],['Wednesday','Oscar','Carl','six','vegetables',2,0]],words=len(words(inputs[-1])),length=len(inputs[-1]),tokens=len(enc.encode_ordinary(inputs[-1]))))
for suffix,value in [('input',inputs),('labels',gold),('lengths',limits)]:
    with (root/(suffix+'.json')).open('x')as f:json.dump(value,f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
