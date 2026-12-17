"""V1033. Offline data contract. Disjoint roles and two-event scope comparisons."""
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


from events_ed_v1033 import *
from data_ed_v779 import tokenizer
from assertion_ed_v1029 import fit
from collections import Counter
enc=tokenizer()
A=Path('research/artifacts')
tr=list(train());test=panels()
assert len(set(r['x']for r in tr))==8192 and not set(NAMES)&set(NOVEL)and not set(THINGS)&set(OTHER)
print('names and things',len(NAMES),len(NOVEL),len(THINGS),len(OTHER))
def dump(name,x):
    with (root/(name+'.json')).open('x')as f:json.dump(x,f)
def npz(name,**kw):
    with (root/(name+'.npz')).open('xb')as f:np.savez(f,**kw)
def role_label(row):
    classes=np.zeros(32,'i')
    for f,indices,p in zip(row['f'],row['mark'],row['verb']):
        for j,i in enumerate(indices):
            assert words(row['x'])[i].lower()==f[j].lower()
            classes[i]=j+1
        classes[p]=6
    for ix in row['cut']:classes[ix]=7
    return classes
def target(s):
    z=enc.encode_ordinary(s)
    assert len(z)in (9,11) and enc.decode(z)==s
    return z+[199998]+[-1]*(11-len(z))
def audit(rows):
    seen=set(r['x']for r in tr)
    assert not any(r['x']in seen for r in rows)
    for r in rows:
        assert len(words(r['x']))<=32 and np.count_nonzero(role_label(r))==13
        for t0 in r['y']:target(t0)
for name,rows in test.items():
    guard();audit(rows)
    assert len(rows)==256
    dump(name+'_text',[r['x']for r in rows])
    if name!='seen':
        for row in rows:
            for f in row['f']:assert f[1].lower()in NOVEL and f[2].lower()in NOVEL and f[4]in OTHER
dump('test',test);dump('training',tr);dump('fit_text',[r['x']for r in tr])
role=np.stack([role_label(r)for r in tr])
indices=np.array([r['mark']for r in tr])
aux=np.array([[f[5:]for f in r['f']]for r in tr])
out=np.array([[target(s)for s in r['y']]for r in tr])
assert role.shape==(8192,32) and out.shape==(8192,2,12)
npz('train',role=role,indices=indices,aux=aux,target=out)
order=np.stack([np.random.default_rng(1033+i).permutation(8192)for i in range(12)]).astype('i')
assert all(np.array_equal(np.sort(p),np.arange(8192))for p in order)
npz('order',order=order)
# Per-event TRAIN supervision for a second lexical detector.
V=json.loads((A/'ed_v1017_dec17/vocab.json').read_bytes())
T=np.load(A/'ed_v1017_dec17/table.npz')['value'][:,:96]
bank=dict(zip(V,T));features=[];q=[]
for row in tr:
    ss=words(row['x'].lower());cut=row['cut'][0]
    for f,chunk in zip(row['f'],[ss[:cut],ss[cut:]]):
        features.append([bank[w]for w in chunk if w in bank and w!='.']);q.append(f[-1])
signed=fit(features,np.array(q))
npz('sign',**signed)
dump('stats',dict(names=[len(NAMES),len(NOVEL)],objects=[len(THINGS),len(OTHER)],maxwords=max(len(words(z['x']))for z in tr+sum(test.values(),[])),tokens=sum(len(enc.encode_ordinary(z['x']))for z in tr),sign=[V[i]for i in (signed['value']@T.T).argmax(1)],sides=Counter(q),verbs=Counter(map(int,aux[:,:,0].flatten()))))
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
