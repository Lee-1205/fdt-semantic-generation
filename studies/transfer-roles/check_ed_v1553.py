"""V1553. Induce two independent sets of context prototypes for unlisted proper nouns from historical training rows."""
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
space=[]
def guard():
    watch.check()
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>105*2**30+10*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==5000 and plan['solve_cap']==0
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



calls=0;solves=0
def tick(n=1,solve=0):
    global calls,solves
    guard();calls+=n;solves+=solve
    assert calls<=plan['max_calls'] and solves<=plan['solve_cap']
def pack_numeric(name,**kw):
    guard()
    # Upper bound on the uncompressed size plus header per attribute before writing.
    assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file()) + sum(v.nbytes+2048 for v in kw.values()) + 2**18 < plan['output_mib']*2**20
    with (root/(name+'.npz')).open('xb')as f:np.savez_compressed(f,**kw)
save=pack_numeric

# Recover only name-like historical unknowns. No query panel or target involved.
import bz2,re
from collections import defaultdict,Counter
from components_ed_v1096 import unit
def fit():
    q=load(979,'rows');x=q['x'];o=q['o'];p=q['part']
    ids=np.flatnonzero((p<85)&(np.add.reduceat((x==1).astype('i'),o[:-1])==1))
    take={int(k):int(i)for k,i in zip(q['ref'][ids],ids)}
    g=read(1094,'grammar')
    vocab=read(900,'keys')['vocab'];index={w:i for i,w in enumerate(vocab)}
    words=read(1096,'roots');seen=set(words)
    unk=defaultdict(list)
    with bz2.open(loc(977,'english.bz2'),'rb')as stream:
        for j,b in enumerate(stream):
            if j%4096==0:guard()
            id0,tail=b.split(b'\t',1)
            row=take.get(int(id0))
            if row is None:continue
            seg=x[o[row]:o[row+1]]
            pieces=re.findall('[a-zA-Z]+|[0-9]+',tail.split(b'\t',2)[1].decode('utf-8'))
            k=int(np.flatnonzero(seg==1)[0])
            if len(seg)!=len(pieces) or not pieces[k].istitle() or len(pieces[k])<3:continue
            w=pieces[k].lower()
            if w in seen or w in index or w in g['known']:continue
            if not all(index.get(a.lower(),1)==u for a,u in zip(pieces,seg)):continue
            unk[w].append((row,k))
    tick()
    # Two independent corpus partitions. No matched instance across halves.
    names=[];emb=[];support=[]
    model=load(1096,'model');ix=model['address'];B=model['D'];mass=model['soft']
    for key,rows in sorted(unk.items()):
        if len(rows)<20:continue
        sides=[[],[]]
        for r,j in rows:
            offset=np.arange(max(0,j-5),min(j+6,o[r+1]-o[r]))
            h=ix[x[o[r]+offset]]
            m=(h>=0)&(offset!=j)
            if m.sum()<2:continue
            z=mass[h[m]].mean(0)
            sides[int(p[r]>=43)].append(z)
        if min(map(len,sides))<8:continue
        tick()
        support.append(list(map(len,sides)))
        names.append(key)
        emb.append([np.mean(a,0) for a in sides])
    H=np.asarray(emb,'f')
    assert len(names)>=2
    out=[];scaled=[]
    for h in H.transpose(1,0,2):
        # Remove dominant function words before selection of the usual 24 shared components.
        s=h-h.mean(0)
        ix=np.argsort(-s,axis=1,kind='stable')[:,:24]
        weights=unit(np.maximum(0,np.take_along_axis(s,ix,1)))
        out.append(unit(np.einsum('ij,ijk->ik',weights,B[ix])))
        scaled.append(weights)
    L,R=out
    S=L@R.T
    hit=np.arange(len(L))
    diff=np.partition(S,-2,axis=1)[:,-2]
    ok=(S.argmax(1)==hit)&(S.argmax(0)==hit)&(S.diagonal()>.7)&(S.diagonal()-diff>.02)&(S.diagonal()-np.partition(S,-2,axis=0)[-2]>.02)
    save('names',left=L,right=R,ok=ok,support=np.array(support))
    record('keys',names)
    record('report',dict(selected=len(ids),types=len(unk),eligible=len(names),matching=int((S.argmax(1)==hit).sum()),reliable=int(ok.sum())))
fit()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
