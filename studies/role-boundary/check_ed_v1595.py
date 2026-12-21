"""V1595. Training-only definition vectors and counterfactual packet exchange."""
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
    assert free>82*2**30+512*2**20+36*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==580 and plan['solve_cap']==0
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

from alternate_ed_v1574 import read_roles
from gloss_ed_v1595 import choose,neighborhood,METHODS
def run():
    bank=dict(load(1571,'bank'));model={k:v[-1]for k,v in load(1570,'coeff').items()}
    desc=load(1594,'compiled')['gloss']
    missing=~load(1589,'prototype')['neighbor'].any(1)
    B=load(1113,'bank')['B']
    dev=load(1100,'dev');o=load(1355,'boundaries')['o']
    nv=neighborhood({k:dev[k]for k in ('p','pw')},o,B,guard)
    natural=load(1107,'dev')['X'][:,:393].copy()
    assert natural.shape==(153559,393)
    save('natural',**choose(natural,nv,bank,model,desc,missing,tick))
    del natural,nv
    z=dict(load(1573,'states'));panel=dict(load(1573,'panel'))
    negvec=load(1528,'vectors')['prior'][read(1096,'roots').index('not')]
    packet,objects,sites=read_roles(panel,read(1144,'classes'),z,read(1094,'grammar')['tags'],negvec,tick)
    x=load(1573,'features')['X'][objects]
    left=neighborhood(z,z['o'],B,guard)[objects]
    pick=choose(x,left,bank,model,desc,missing,tick)
    save('inspect',sites=sites,**pick)
    col=METHODS.index('augmented')
    orig=packet['roles'][:,6].copy()
    variants=['original'];choices=[orig];valid=[packet['valid']]
    def project(j):
        v=bank['out'][j].copy()
        v[j<0]=0
        return v
    for k in ('full','alternative'):
        for c,method in enumerate(METHODS):
            y=project(pick[k][:,c])
            choices.append(y);valid.append(packet['valid'] & y.any(1));variants.append(k+'_'+method)
    # Collect all ordered context donors on the same prior. Selection of
    # contrasting pairs by the reviewer happens only after decoding is closed.
    g=pick['group'];i,j=np.nonzero((g[:,None]==g)&(g[:,None]>=0))
    assert np.allclose(x[i,9:201],x[j,9:201])
    counter=x[i].copy();counter[:,201:297]=x[j,201:297]
    from read_ed_v1102 import unit
    counter[:,297:]=unit(counter[:,105:201]*counter[:,201:297])
    cf=choose(counter,left[j],bank,model,desc,missing,tick)['alternative'][:,col]
    # Preserve the recipient's morphology. Only identical prior + morphology
    # force equality with the donor's choice. Retain other exchanges separately.
    same=(counter[:,:201]==x[j,:201]).all(1)
    assert np.all(same[i==j]) and np.array_equal(cf[same],pick['alternative'][j[same],col])
    save('exchange',recipient=i,donor=j,out=cf,matched=same)
    data={k:np.concatenate([v]*len(choices)+[v[i]],axis=0)for k,v in packet.items()}
    data['roles'][:,6]=np.concatenate(choices+[project(cf)])
    data['valid']=np.concatenate(valid+[packet['valid'][i]&project(cf).any(1)])
    assert all(np.isfinite(a).all()for a in data.values())
    save('packet',**data)
    record('protocol',dict(methods=METHODS,variants=variants,n=len(g),donors=len(i),
      primary='augmented vs gate, permuted definitions and same-form rotated control, including alternative-only support. Roles are fixed during readout. All outputs before scoring.'))
run()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
