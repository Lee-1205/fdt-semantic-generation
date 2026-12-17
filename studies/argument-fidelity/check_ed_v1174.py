"""V1174. TRAIN-only root readout and fuzzy grammatical markers. Count distribution cutoffs. No panel targets."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==2 and plan['solve_cap']==0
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


from components_ed_v1096 import unit
from collections import Counter
# Prior and lexical packet are separate coordinate selections.
q=dict(load(1113,'train'));gram=read(1094,'grammar');B=load(1113,'bank')['B']
v=read(900,'keys')['vocab'];c=load(981,'memory95')['count']
bk=load(1092,'shared')['word'];r=read(1094,'roots')
assert np.array_equal(np.flatnonzero((c>=10)&(np.arange(len(v))>=2)),bk)
assert len(r)==len(bk)==20307 and c[0]==0
minor=(c<10)&(np.arange(len(v))>=2)&(c>0)
audit=dict(unknown=int(c[1]),cut_positions=int(c[minor].sum()),rare_types=int(minor.sum()),freq10=len(bk),total=int(c.sum()))
assert audit['unknown']+audit['cut_positions']==301065
codes=load(1165,'codes');R=read(1096,'roots');idx={w:i for i,w in enumerate(R)}
from residual_ed_v1165 import project
lp=project(codes['address'],codes['mass'],B,guard)
assert lp.shape==(14097,192)
# Mask the head down to unambiguous entries for which TRAIN has an orthographic base.
canonical={int(j):l for j,l in zip(bk,r) if v[j]!=l}
record('inflections',canonical)
# Numeric lexicon with positive evidence for nominality. No lookup of evaluation spellings.
nv=np.array([['n'in gram['known'].get(w,[]),'v'in gram['known'].get(w,[])]for w in R])
T=load(1144,'train')['target'];C=read(1144,'classes')['rel']
Y=load(1114,'train')['y'];V=read(1114,'vocab')
n=Counter(Y);by={cl:Counter(Y[T[:,3]==C.index(cl)])for cl in ['obl:unmarked','det','aux','advmod']}
# Reconstruct the same 4 bare adjunct cues in lexical space, and frequent nominal determiners.
def markers(cl,low,p):
    rows=[j for j,t in by[cl].items()if t>=low and t>=p*n[j]and V[j].lower()in idx]
    return lp[[idx[V[j].lower()]for j in rows]]
ad=markers('obl:unmarked',8,.65);dt=markers('det',20,.8)
assert len(ad)>=3 and len(dt)>0
save('cues',ad=ad,dt=dt,noun=lp[nv[:,0]],nominal=nv[:,0])
audit.update(aliases=len(canonical),markers=len(ad),determiners=len(dt),nominals=int(nv[:,0].sum()))
guard()
assert np.allclose(lp[:32],project(codes['address'][:32],codes['mass'][:32],B,guard))
record('summary',audit)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=2,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
