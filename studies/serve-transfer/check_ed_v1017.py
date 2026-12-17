"""V1017. Paired grammar and cue diversity. Only offline supervision labels."""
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


from reports_ed_v1017 import make,CUES
from collections import Counter
A=Path('research/artifacts')
w=json.loads((A/'ed_v900_dec17/keys.json').read_bytes())['vocab']
lex=np.load(A/'ed_v998_dec17/memory2489.npz')['lex']
ix=np.flatnonzero((lex**2).sum(1)>.01);assert len(ix)==20307
v=[w[i]for i in ix]+['.','<eos>']
look={s:i for i,s in enumerate(v)}
t=np.concatenate((lex[ix],np.zeros((2,96),'f')),0)
t=np.pad(t,((0,0),(0,2)));t[-2,-2]=t[-1,-1]=1
assert np.allclose(np.linalg.norm(t,axis=1),1,atol=.00001)
tr,val=make()
assert all(t0['facts']==t1['facts']and t0['y']==t1['y']for t0,t1 in zip(*tr))
def put(n,x):
    with (root/(n+'.json')).open('x')as z:json.dump(x,z)
def npz(n,**kw):
    with (root/(n+'.npz')).open('xb')as z:np.savez(z,**kw)
def target(y):
    y=[look[k]for k in y.split()]+[look['<eos>']]
    assert len(y)<=20
    return y+[-1]*(20-len(y))
stats={}
for name,rows in dict(narrow=tr[0],broad=tr[1],**val).items():
    guard()
    assert all(len(x['x'].split())<=22 and all(k in look for k in x['x'].split()) for x in rows)
    f=np.array([r['facts'][-2:]for r in rows])
    assert all(i==len(rows)//8 for i in Counter(map(tuple,f)).values())
    y=np.stack([target(r['y'])for r in rows])
    roles=np.stack([r['marks']for r in rows])
    assert all([r['x'].split()[i]for i in mark]==r['facts'][:5]for r,mark in zip(rows,roles))
    put(name+'_text',[x['x']for x in rows])
    stats[name]=dict(n=len(rows),cues=len(set((r['facts'][-2],r['cue'])for r in rows)),modes=sorted(set(r['mode']for r in rows)),max=max(len(r['x'].split())for r in rows))
    if name=='broad':npz('train',role=roles,aux=f,target=y)
    elif name=='narrow':old=(roles,f,y)
    if name=='broad':assert all(np.array_equal(j,k)for j,k in zip(old,(roles,f,y)))
order=np.stack([np.random.default_rng(1017+i).permutation(8192)for i in range(12)]).astype('i')
assert all(np.array_equal(np.sort(i),np.arange(8192))for i in order)
npz('order',order=order)
npz('table',value=t,keys=ix)
put('vocab',v);put('stats',stats);put('references',val)
put('fit',tr)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
