"""V1705. Train-free fuzzy encoding of sanitized verb definitions and separated ancestry control"""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from memory_ed_v1637 import Watch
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
    sample=watch.check()
    assert sample['ram']>=8*2**30
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>82*2**30+512*2**20+42*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==22 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

A=Path('research/artifacts')
def loc(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(loc(i,n+'.json').read_bytes())
def load(i,n):return np.load(loc(i,n+'.npz'),allow_pickle=False)
def save(n,**kw):
    guard()
    assert sum(f.stat().st_size for f in root.rglob('*')if f.is_file())+sum(t.nbytes+2048 for t in kw.values())+2**18 < plan['output_mib']*2**20
    with (root/(n+'.npz')).open('xb')as f:np.savez_compressed(f,**kw)
def record(n,j):
    guard()
    assert sum(f.stat().st_size for f in root.rglob('*')if f.is_file())+len(json.dumps(j,allow_nan=False,indent=1).encode())+2**18 < plan['output_mib']*2**20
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
from collections import defaultdict
from components_ed_v1096 import unit
import zipfile,re
V=load(1528,'vectors')['prior']
L=read(1096,'roots');idx={w:i for i,w in enumerate(L)};g=read(1094,'grammar')
counts=load(1096,'model')['counts']
words=[];defs=[];parent=[];antonym=[];codes=[];excluded=0
# Make separate representations per meaning using unquoted definition contents.
# Removing all tag forms of the head words avoids a self-identity shortcut.
forms=defaultdict(set)
for key,v in g['forms'].items():
    if v in idx:forms[key.split('|')[0]].add(idx[v])
def roots(w):
    return ({idx[w]} if w in idx else set())|forms[w]
with zipfile.ZipFile(loc(898,'wordnet31.zip'))as z:
    for j,line in enumerate(z.open('wordnet31/data.verb')):
        if not j%1000:tick()
        if line.startswith(b' '):continue
        prefix,gloss=line.decode('latin1').split('|',1);p=prefix.split()
        end=4+2*int(p[3],16)
        names=p[4:end:2]
        known=[idx[w] for w in names if w in idx]
        codes.append(int(p[0]));words.append(known)
        taboo=set().union(*(roots(w)for w in re.findall('[a-z]+',' '.join(names).lower())))
        bag=set()
        for t in re.findall('[a-z]{3,}',gloss.lower().split('"')[0]):
            q=roots(t)
            if q&taboo:excluded+=1;continue
            if t in idx:bag.add(idx[t])
            elif len(q)==1:bag.update(q)
        assert not bag&taboo
        defs.append(sorted(bag))
        for a in range(end+1,end+1+4*int(p[end]),4):
            if p[a+2]!='v':continue
            if p[a]=='@':parent.append([len(words)-1,int(p[a+1])])
            if p[a]=='!':antonym.append([len(words)-1,int(p[a+1])])
code={k:i for i,k in enumerate(codes)}
h,f=map(np.asarray,zip(*[(j,i)for j,t in enumerate(words)for i in t]))
j,x=map(np.asarray,zip(*[(j,i)for j,t in enumerate(defs)for i in t]))
weights=np.clip(np.log(counts.sum()/np.maximum(counts,1))-4,0,6).astype('f')
summed=np.zeros((len(words),192),'f')
np.add.at(summed,j,V[x]*weights[x,None])
defined=summed.any(1)
cent=unit(summed)[defined].mean(0)
Z=unit(unit(summed)-cent);Z[~defined]=0
def mean(v):
    o=np.zeros((len(L),v.shape[-1]),'f');np.add.at(o,f,v[h]);return unit(o)
gloss=mean(Z)
# Separate supervised taxonomy arm. Both directions are deliberately retained separately.
up=np.zeros_like(Z);down=np.zeros_like(Z)
a,b=np.asarray([(j,code[p])for j,p in parent]).T
np.add.at(up,a,Z[b]);np.add.at(down,b,Z[a])
combined=mean(unit(Z+.5*unit(up)+.25*unit(down)))
# Test whether direction-blind topics promote pairs of opposites.
ant=set()
for left,right in antonym:
    for u in words[left]:
        for v in words[code[right]]:
            if u!=v:ant.add(tuple(sorted([u,v])))
rng=np.random.default_rng(1705)
perm=mean(Z[rng.permutation(len(Z))])
tick()
assert np.isfinite(gloss).all() and np.isfinite(combined).all()
save('meaning',gloss=gloss,combined=combined,perm=perm)
save('checking',f=f,h=h,ant=np.array(sorted(ant)),parent=np.stack([a,b],1))
record('protocol',dict(head_exclusions=excluded,edges=len(a),senses=len(Z),terms=len(np.unique(f)),nonempty=int(defined.sum()),antonyms=len(ant)))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
