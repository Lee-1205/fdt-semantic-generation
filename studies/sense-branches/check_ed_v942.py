"""V942. Verify pre-pool distributions against the immutable V929 bank."""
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


from branches_ed_v942 import fit
from collections import defaultdict,Counter
import zipfile
A=Path('research/artifacts')
vocab=json.loads((A/'ed_v900_dec17/keys.json').read_bytes())['vocab'];w2={w:i for i,w in enumerate(vocab)}
wn=A/'ed_v898_dec17/wordnet31.zip'
model,direct,keys=fit(wn,vocab,guard)
with zipfile.ZipFile(wn)as data:
    legal={ln.split()[0].decode()for ln in data.open('wordnet31/index.sense')if b'%1:'in ln or b'%2:'in ln}
    exc=defaultdict(set)
    for part in ['noun','verb']:
        for row in data.open('wordnet31/'+part+'.exc'):
            w,*terms=row.decode('latin1').lower().split()
            exc[w].update(w2[t]for t in terms if t in w2)
base=dict(np.load(A/'ed_v929_dec17/graph.npz'))
expanded=np.load(A/'ed_v933_dec17/graph.npz')
inherit=defaultdict(set)
for i,j in expanded['inherited']:inherit[int(i)].add(int(j))
# Exact shape-level reconstruction for all unexpanded forms. Recover sparse mass.
S=model['offset'];cols=model['group'];weight=model['mass']
assert len(S)==70185 and cols.min()==0 and cols.max()==8022
checked=0;maxdiff=0.;emptydef=0
for ix,sub in direct.items():
    if checked%2000==0:guard()
    votes=Counter()
    for j in sub:
        l,h=S[j:j+2]
        if l==h:emptydef+=1
        for k,v in zip(cols[l:h],weight[l:h]):votes[int(k)]+=float(v)
    a,b=base['offset'][ix:ix+2]
    assert set(votes)==set(base['id'][a:b])
    if not votes:continue
    den=sum(votes.values())
    delta=max(abs(votes[int(i)]/den-float(v))for i,v in zip(base['id'][a:b],base['mass'][a:b]))
    maxdiff=max(maxdiff,delta);checked+=1
assert checked==58056 and maxdiff<2e-7
# Split mapping keeps original priors (unexpanded and V933). Also compile optional
# augmented morphology to avoid missing homographs such as "saw" and "left".
off=[0];ix=[];seed=[];extra=[];extra_off=[0]
for i,w in enumerate(vocab):
    if i%6000==0:guard()
    parents=inherit[i] if i in inherit else [i]
    dist=Counter()
    for j in parents:
        legal_s=[k for k in direct.get(j,())if S[k+1]>S[k]]
        for k in legal_s:dist[k]+=1./len(legal_s)
    den=sum(dist.values())
    for k,v in sorted(dist.items()):ix.append(k);seed.append(v/den)
    off.append(len(ix))
    u=set(dist)|set(direct.get(i,()))
    for j in exc.get(w,()):u.update(direct.get(j,()))
    if len(w)>3:
        for end,suf in [('s',''),('es',''),('ies','y'),('ing',''),('ing','e'),('ed',''),('ed','e'),('ied','y')]:
            if w.endswith(end):u.update(direct.get(w2.get(w[:-len(end)]+suf,-1),()))
    extra.extend(sorted(u));extra_off.append(len(extra))
assert np.array_equal(np.diff(off)>0,np.diff(expanded['offset'])>0)
model.update(rows=np.array(ix,'i'),ptr=np.array(off,'i'),seed=np.array(seed,'f'),more=np.array(extra,'i'),ext=np.array(extra_off,'i'))
with (root/'definition.npz').open('xb')as f:np.savez(f,**model)
# Key translation available solely to training and later to scoring.
mapped={k:sorted(v)for k,v in keys.items()if k in legal}
with (root/'translation.json').open('x')as f:json.dump(mapped,f)
stats=dict(verified=checked,maxdiff=maxdiff,defs=len(S)-1,missing_edges=emptydef,
           forms=int((np.diff(off)>0).sum()),poly=int((np.diff(off)>1).sum()),max_arity=int(np.diff(off).max()),extended=int((np.diff(extra_off)>0).sum()),
           legal=len(mapped),unmapped=len(keys)-len(mapped),multiple=sum(len(v)>1 for v in mapped.values()))
with (root/'audit.json').open('x')as f:json.dump(stats,f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,stats=stats,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
