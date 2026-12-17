"""V1210. V1209. Train-only valency statistics for a conservative numerical check. No word overrides."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==1 and plan['solve_cap']==0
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



from residual_ed_v1165 import project
c=read(1144,'classes');t=load(1144,'train')['target']
G=read(1094,'grammar');ix={s:i for i,s in enumerate(read(1096,'roots'))}
with load(1113,'train')as f:o=f['o'];tag=f['g']
w=[v.lower()for row in read(1093,'train_words')for v in row]
assert len(w)==len(t)==len(tag)==o[-1]
gov=t[:,2];off=np.repeat(o[:-1],np.diff(o))
obj=(gov>=0)&(t[:,3]==c['rel'].index('obj'))
attached=np.bincount((gov+off)[obj],minlength=len(t))>0
lemma=np.array([ix.get(G['forms'].get(s+'|'+G['tags'][j],s),-1)for s,j in zip(w,tag)])
verb=(t[:,4]==c['pos'].index('VERB'))&(lemma>=0)
def hist(m):return np.bincount(lemma[m],minlength=len(ix))
total=hist(verb);trans=hist(verb&attached)
# Require at least ten observations. Laplace-smoothed object rate below 1/8.
rows=np.flatnonzero((total>=10)&(8*(trans+1)<total+2))
code=load(1165,'codes');B=load(1113,'bank')['B']
P=project(code['address'][rows],code['mass'][rows],B,guard)
assert P.shape==(len(rows),192) and len(rows)>0
save('frequencies',total=total,trans=trans,index=rows)
save('numeric',weak=P,ad=load(1174,'cues')['ad'])
record('statistics',dict(weak=len(rows),verb_sites=int(verb.sum()),with_object=int(attached[verb].sum())))

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=1,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
