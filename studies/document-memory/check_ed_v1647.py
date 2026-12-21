"""V1647. Bind neutral clause objects to a history-conditioned semantic alternative with no source text."""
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
    assert free>82*2**30+512*2**20+64*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==100 and plan['solve_cap']==0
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

from range_ed_v1642 import extract,choose,METHODS
from alternate_ed_v1574 import read_roles
from morph_ed_v1094 import TARGET
from read_ed_v1102 import embed
def inspect():
    M=dict(load(1642,'readout'));bank=dict(load(1571,'bank'))
    z=dict(load(1646,'states'));panel=dict(load(1646,'panel'));f=dict(load(1646,'memory'))
    B=load(1113,'bank')['B']
    neg=load(1528,'vectors')['prior'][read(1096,'roots').index('not')]
    tags=read(1094,'grammar')['tags']
    packet,obj,sites=read_roles(panel,read(1144,'classes'),z,tags,neg,tick)
    p=f['o'][f['last']]+obj-z['o'][:-1]
    f['mark']=np.array([1+TARGET.index(tags[j]) if tags[j] in TARGET else 0 for j in f['g']])
    _,P,_=embed(f,p,p,B)
    q=P@bank['key'].T;g=q.argmax(1);r=np.arange(len(p))
    peak=q[r,g];q[r,g]=-2;g[(peak<=.9999)|(q.max(1)>=.9999)]=-1
    X,d,doc,_=extract(f,f,p,B,tick,guard,M)
    assert np.array_equal(doc,r)
    # swap diagnostic only. Other documents drawn by a fixed index rotation, without labels.
    pred=choose(X,g,M,np.roll(r,1),tick)
    save('inspect',group=g,pos=p,depth=d,sites=sites,**pred)
    variants=['original'];choices=[packet['roles'][:,6].copy()];valid=[packet['valid']]
    for k in ('full','alternative'):
        for j in (0,1,5,6,10):
            a=pred[k][:,j];y=bank['out'][a].copy()
            y[a<0]=0
            choices.append(y);valid.append(packet['valid'] & y.any(1));variants.append(k+'_'+METHODS[j])
    data={k:np.concatenate([v]*len(choices),axis=0) for k,v in packet.items()}
    data['roles'][:,6]=np.concatenate(choices);data['valid']=np.concatenate(valid)
    assert all(np.isfinite(a).all() for a in data.values())
    save('packet',**data)
    record('protocol',dict(methods=METHODS,variants=variants,n=len(p),syntax=int(packet['valid'].sum()),known=int((g>=0).sum())))
inspect()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
