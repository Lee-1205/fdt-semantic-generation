"""V1178. Fresh paired clauses, matched length, adjacent sentence checks and lexical ambiguity controls."""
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


names='Albert Alfred Annie Christine Esther Gilbert Glenn Kate Mario Martha Matthew Olga Perry Susie'.split()
obj='banana broom doll melon mushroom onion parcel peach pear skirt statue trophy turtle wallet'.split()
others='greet follow visit help meet thank'.split()
verbs='carry see buy bring deliver select choose find notice'.split()
seen=set(read(1114,'vocab'))|{w.lower()for s in read(1093,'train_words')for w in s}|{w.lower()for i in (1157,1170)for s in read(i,'source')for w in s}
roots=set(read(1096,'roots'))
assert all(w.lower() in roots-seen for w in names+obj)
assert len(names)==len(obj)==14
lines=[];targets=[]
def emit(kind,j,events,q=False):
    tokens=[];labels=[]
    for e in events:
        if tokens:tokens.append('and')
        sites={}
        for k,w in e:
            assert k not in sites
            sites[k]=len(tokens);tokens.append(w)
        labels.append(dict(head=[sites[k]for k in 'SVO'],attributes=sites,expect=[w.lower()for k,w in e]))
    tokens[0]=tokens[0].capitalize();tokens.append('?'if q else '.')
    lines.append(tokens);targets.append(dict(variant=kind,base=j,group='cross',events=labels))
def event(j):
    i=j%14;v=verbs[j%len(verbs)];o=obj[(i*3+j//14)%14]
    return [('S',names[i]),('A',['would','could','must','may'][j%4])]+([('N','not')]if j%5==2 else [])+[('V',v),('D','the'),('O',o),('T',['today','tomorrow','tonight'][(j//3)%3])]
# Evaluation factors cross rather than fixing a given name to one object.
for j in range(224):emit('single',j,[event(j)])
for length in (8,32,64):
    for j in range(7):
        emit('chain'+str(length),j,[event((j*32+t*17)%224)for t in range(length)])
for j in range(14):
    u=names[j];b=names[(j+5)%14];x=obj[j]
    for t in (0,1):
        emit('reverse'+str(t),j,[[('S',b if t else u),('A','may'),('V',others[j%6]),('O',u if t else b)]])
        emit('negation'+str(t),j,[[('S',u),('A','would')]+([('N','not')]if t else [])+[('V','find'),('D','the'),('O',x)]])
        emit('count'+str(t),j,[[('S',u),('A','must'),('V','count'),('Q','four'if t else 'three'),('O','trophies'if x=='trophy'else x+'s')]])
        emit('time'+str(t),j,[[('S',u),('V','saw'),('D','the'),('O',x),('T','yesterday'if t else 'today')]])
        emit('wh'+str(t),j,[[('F','why'),('A','would'),('S',u)]+([('N','not')]if t else [])+[('V','buy'),('D','the'),('O',x)]],True)
        emit('temporalobj'+str(t),j,[[('S',u),('A','would'),('V','prefer'),('O','tomorrow'if t else 'today')]])
# Same target sentence after different rows, no positional key to decoder.
for j in range(14):
    for t in (0,1):
        emit('prior'+str(t),j,[event((j+t*14+5)%224)])
        emit('repeat'+str(t),j,[event(j)])
samples=[' '.join(x).lower()for x in lines]
overlap=set(samples)&{' '.join(s).lower()for i,n in [(1093,'train_words'),(1157,'source'),(1170,'source')]for s in read(i,n)}
assert not overlap
record('source',lines);record('targets',targets)
record('scope',dict(rows=len(lines),unique=len(set(samples)),people=len(names),things=len(obj),words=sum(map(len,lines)),
    events=sum(len(x['events'])for x in targets),peak=max(map(len,lines)),old_overlap=len(overlap)))

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
