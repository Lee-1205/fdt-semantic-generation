"""V1612. Compile independent case and finite-form evidence from existing morphology training counts."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from memory_ed_v1605 import Watch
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
    assert sample['peak_private']<1500*2**20 and sample['ram']>=8*2**30
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>82*2**30+512*2**20+43*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==12 and plan['solve_cap']==0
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
# Preserve ambiguity. Construct three possible fuzzy readings at every position.
# Grammatical function features have no content IDs, and none receive row labels.
from morph_ed_v1094 import propose
from joint_ed_v1612 import corroborate
g=read(1094,'grammar')
lex=read(1096,'roots');idx={w:i for i,w in enumerate(lex)}
V=load(1528,'vectors')
lines=read(1600,'source')
tokens=[w.lower() for s in lines for w in s]
n=len(tokens)
idxs=np.full((n,3),-1,'i')
op=np.zeros((n,6),bool)
for i,w in enumerate(tokens):
    if i%512==0:tick()
    base=propose(w,'VBD',g);plural=propose(w,'NNS',g)
    # Only allow a verbal alternative if the form has independent past evidence.
    known=(w+'|VBD' in g['forms'] or w+'|v' in g['irregular'] or
           w.endswith('ed') and ('v' in g['known'].get(base,[]) or w+'|VBN' in g['forms']))
    inflected=w.endswith('s') and plural!=w and 'n' in g['known'].get(plural,[])
    idxs[i]=[idx.get(w,-1),idx.get(base,-1) if known else -1,idx.get(plural,-1) if inflected else -1]
    op[i]=[w in {'never','neither','nor','no','without','not'}, w in {'or','and','but','that','if','when'},
           w in {'may','might','can','could','will','should','must','would','shall'},w=='not',
           w in {'one','a','an'},w in {'two','three','four','five','six','seven','eight','nine','ten','many','several'}]
# No raw word, index, length fingerprint or sense category in numeric output.
arrays={}
for name in ['prior','residual','membership','weight']:
    values=V[name][idxs].copy();values[idxs<0]=0
    arrays[name]=values
save('options',strong=np.array([corroborate(g,w) for w in tokens],bool),**arrays,op=op,o=np.r_[0,np.cumsum(list(map(len,lines)))])
record('protocol',dict(options=['uninflected','past','plural'],rows=len(lines),sites=n,unmasked=list(map(int,(idxs>=0).sum(0)))))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
