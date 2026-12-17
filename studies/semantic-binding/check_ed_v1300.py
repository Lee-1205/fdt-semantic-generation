"""V1300. New paired subordinate distractors and leading positives with the identical head clause."""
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
    assert free>108*2**30+2*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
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



calls=0;solves=0
def tick(n=1,solve=0):
    global calls,solves
    guard();calls+=n;solves+=solve
    assert calls<=plan['max_calls'] and solves<=plan['solve_cap']
# Cross two anaphora-free clause boundaries with matched positive and negative controls.
# Same location, main subject and action. Either the main subject acts
# in that location, or an independent subordinate subject waits there.
S=[];G=[]
for i,name in enumerate('Homer Parker Mozart Einstein'.split()):
    for j,obj in enumerate('physicist geologist dancer miner'.split()):
        for k,location in enumerate('courtyard casino orchard supermarket'.split()):
            for neg in (0,1):
                site=['near','the',location]
                clause=[name,'will']+['not']*neg+['observe','the',obj]
                other=['While',('Alice','James','Thomas','John')[(i+j)%4],'waits']
                options=[[site[0].title()]+site[1:]+[',']+clause,other+site+[',']+clause]
                for y,row in enumerate(options):
                    S.append(row+['.'])
                    G.append(dict(pair=len(G)//2,positive=not y,neg=neg,head=[row.index(name),row.index('observe'),row.index(obj)],
                                  core=' '.join(clause).lower(),phrase=' '.join(site)))
assert len(S)==len({tuple(k)for k in S})==256
idx=np.random.default_rng(1300).permutation(len(S))
tick();record('source',[S[i]for i in idx]);record('reference',[G[i]for i in idx])
record('report',dict(pairs=128,distinct_sentences=len(S)))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
