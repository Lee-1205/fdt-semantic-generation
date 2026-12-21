"""V1864. Avoid adverb inference with exclusively proper bases. Natural morphology controls included"""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from memory_ed_v1799 import Watch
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
    assert free>82*2**30+512*2**20+4*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==15 and plan['solve_cap']==0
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
from constraints_ed_v1846 import licensed
g=read(1094,'grammar')
vocab=set(read(1096,'roots'))
def viable(w):
    if licensed(w,g):return True
    if not (len(w)>=3 and w.isascii() and w.isalpha() and w.endswith('ly')):return False
    # Productive adjective derivation needs a stem. Include y -> i and -le -> -ly.
    b=w[:-2]
    stem={b,b+'le'}
    if b.endswith('i'):stem.add(b[:-1]+'y')
    def productive(b):
        seen=g['seen'].get(b)
        if not seen:return True
        noun=sum(seen[g['tags'].index(t)] for t in ('NNP','NNPS'))
        return noun<sum(seen)
    return not any(productive(b) for b in stem & vocab)
def morphology(src):
    tick()
    w=[x.lower()for row in read(src,'source')['sentences']for x in row]
    def has(t,tag):
        return t+'|'+tag in g['forms'] or (t.endswith('ed') and t+'|v'in g['irregular'])
    save('morph'+str(src),eligible=np.array([viable(x)for x in w]),
        tense=np.array([[has(x,k)for k in ('VBD','VBN')] for x in w]))
for s in (1813,1827,1842,1853,1860):morphology(s)
tick()
w=[u.lower()for line in read(1093,'dev_words')for u in line]
save('eligibility',before=np.array([licensed(u,g) for u in w]),after=np.array([viable(u)for u in w]))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
