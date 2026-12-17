"""V1186. Unseen English names and objects, fronted adverb crossed with modality, polarity, subject order and coordination."""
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



# Short workers wait for explicit identity capture before sampling data.
for _ in range(100):
    guard()
    status=json.loads((root/'cpu_preflight_owned/state.json').read_text(encoding='utf-8-sig'))
    if status.get('actual',{}).get('identity_verified') and status['actual']['ProcessId']==os.getpid():break
    time.sleep(.05)
else:raise RuntimeError('no verified identity')

names='Abraham Adam Aurora Betty Chad Floyd Gregory Isaac Jackson Phil Roland Tomas'.split()
things='biscuit bone coat crown cushion diamond grape lid marker needle stool sword'.split()
v='choose draw find hide notice bring'.split()
aux='can will could should'.split()
front='why when where how'.split()
human='help greet thank visit meet follow'.split()
seen={w.lower()for i,k in [(1093,'train_words'),(1157,'source'),(1170,'source'),(1178,'source')]for s in read(i,k)for w in s}
roots=set(read(1096,'roots'));g=read(1094,'grammar')
assert all(w.lower()in roots-seen for w in names+things)
assert all(w.lower()not in g['seen']for w in names+things)
lines=[];targets=[]
def emit(variant,j,parts,ask=True):
    w=[];events=[]
    for part in parts:
        if w:w.append('and')
        slots={}
        for tag,word in part:
            assert tag not in slots
            slots[tag]=len(w);w.append(word)
        events.append(dict(head=[slots[k]for k in 'SVO'],attributes=slots,expect=[x.lower()for _,x in part]))
    w[0]=w[0].capitalize()
    w.append('?'if ask else '.')
    lines.append(w);targets.append(dict(group='unseen',variant=variant,base=j,events=events))
for j in range(48):
    guard();a=names[j%12];b=names[(j+5)%12];item=things[(5*j+j//12)%12]
    pred=v[(j+j//12)%6];adv=front[(j+j//12)%4];modal=aux[(j//3+j//12)%4]
    tail=[('V',pred),('D','the'),('O',item)]
    for sign in range(2):
        neg=[('N','not')] if sign else []
        q=[('A',modal),('S',a)]+neg+tail
        emit('modal'+str(sign),j,[q])
        emit('wh'+str(sign),j,[[('F',adv)]+q])
        emit('do'+str(sign),j,[[('F',adv),('A','did'),('S',a)]+neg+tail])
        emit('pronoun'+str(sign),j,[[('F',adv),('A',modal),('S','they')]+neg+tail])
        emit('reverse'+str(sign),j,[[('F',adv),('A',modal),('S',a if not sign else b),('V',human[(j+j//12)%6]),('O',b if not sign else a)]])
        emit('plain'+str(sign),j,[[('S',a),('A',modal)]+neg+tail],False)
    emit('clitic',j,[[('F',adv),('A','did'),('N',"n't"),('S',a)]+tail])
    emit('time',j,[[('S',a),('A',modal)]+tail+[('T',['today','tomorrow'][j%2])]],False)
    emit('quantity',j,[[('S',a),('A',modal),('V','count'),('Q',['two','five'][j%2]),('O',item+'s')]],False)
# New independent clauses; test both short and a joined context for the same lexical content.
def clause(j):
    return [('S',names[j%12]),('A',aux[(j+j//12)%4])]+([('N','not')]if j%3==0 else [])+[('V',v[(j+j//12)%6]),('D','the'),('O',things[(j*5+j//12)%12]),('T',['today','tomorrow'][j%2])]
for j in range(96):emit('isolated',j,[clause(j)],False)
for j in range(4):emit('chain',j,[clause((j*24+11*i)%96)for i in range(64)],False)
# Cross sentence independence including two histories for each same target.
for j in range(12):
    for k in (0,1):
        emit('history'+str(k),j,[clause(j+k*12+1)],False)
        emit('repeat'+str(k),j,[clause(j)],False)
assert len(lines)==868
words={' '.join(w).lower()for w in lines}
for i,k in [(1093,'train_words'),(1157,'source'),(1170,'source'),(1178,'source')]:
    assert not words.intersection(' '.join(l).lower()for l in read(i,k))
record('source',lines);record('targets',targets)
record('scope',dict(names=len(names),objects=len(things),rows=len(lines),unique=len(words),events=sum(len(e['events'])for e in targets),
                     tokens=sum(map(len,lines)),max_tokens=max(map(len,lines)),in_web_training=0,all_in_fuzzy=True))

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
