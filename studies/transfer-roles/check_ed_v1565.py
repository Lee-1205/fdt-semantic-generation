"""V1565. Cross-corpus diagnostic on noun roles without evaluation root supervision."""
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
    assert free>105*2**30+6*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==150 and plan['solve_cap']==4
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

from combine_ed_v1097 import packet
from components_ed_v1096 import unit
from morph_ed_v1094 import propose
def compare():
    # No audit labels or decoded text are available here. Every predicted object is excluded.
    msg=dict(load(1561,'packet'));s=dict(load(1557,'states'));idx=np.flatnonzero(msg['valid'])
    v=dict(load(1528,'vectors'));q=dict(load(1096,'model'));lex=read(1096,'roots')
    obj=msg['roles'][idx,6];match=obj@v['residual'].T
    rid=match.argmax(1)
    assert np.all((match>.9999).sum(1)==1)
    at=[];freq=[]
    for i,r in zip(idx,obj):
        l,h=s['o'][i:i+2]
        hit=np.flatnonzero(s['res'][l:h]@r>.9999)
        assert len(hit)>0
        freq.append(len(hit));at.append(l+hit[-1])
    tick()
    keys=read(900,'keys');g=read(1094,'grammar')
    data=load(900,'split');limit=read(900,'meta')['fit_sc']
    assert limit==28888
    o=data['offsets'][:limit+1];ids=data['ids'][:o[-1]];label=data['labels'][:o[-1]]
    assert len(ids)==677149 and (label>=0).sum()==130460
    fam=q['address'][ids];assert fam.min()>=-1
    yes='ANIMAL ARTIFACT FOOD NATURALOBJECT PLANT POSSESSION SUBSTANCE'.split()
    no='ACT COGNITION COMMUNICATION EVENT FEELING PROCESS STATE'.split()
    def mask(names):return np.isin(label,[keys['classes'].index('n.'+k) for k in names])
    y=mask(yes).astype('i1')-mask(no).astype('i1')
    wanted=(y!=0)&(fam>=0)
    names={lex[k] for k in rid}
    def different(w):
        return w.lower()not in names and all(propose(w,t,g) not in names for t in ['NN','NNS'])
    exc=[k for k in np.unique(ids[wanted])if not different(keys['vocab'][k])]
    use=np.flatnonzero(wanted & ~np.isin(fam,rid) & ~np.isin(ids,exc))
    assert not np.intersect1d(fam[use],rid).size
    tick()
    ctx=packet(q,fam,o,guard)[use]
    B=unit(load(1113,'bank')['B'][:,96:])
    assert np.allclose(B,unit(q['D'][:,96:]),atol=1.e-5)
    c=np.empty_like(ctx)
    for k in range(0,len(c),512):
        tick();b=slice(k,k+512)
        cue=unit(np.maximum(unit(ctx[b])@B.T-.12,0))
        col=np.argpartition(-cue,23,axis=1)[:,:24];col.sort(axis=1)
        mass=np.take_along_axis(cue,col,axis=1).astype('f2').astype('f')
        c[b]=unit(np.einsum('ij,ijk->ik',mass,B[col]))
    def design(j,x):
        p=v['prior'][j]
        return [v['residual'][j],p,x,np.column_stack([p,x])]
    train=design(fam[use],c);test=design(rid,s['C'][at])
    y=y[use].astype('d');wt=np.where(y>0,.5/(y>0).mean(),.5/(y<0).mean())
    columns=[]
    for x,z in zip(train,test):
        tick(1,1)
        mean=wt@x/len(y)
        X=x-mean
        mat=(X.T*wt)@X+.25*np.eye(X.shape[1])
        theta=np.linalg.solve(mat,X.T@(y*wt))
        columns.append((z-mean)@theta)
    scores=np.column_stack(columns);assert np.isfinite(scores).all()
    save('probe',i=idx,head=rid,position=np.array(at),matches=np.array(freq),site=use,training_roots=fam[use],score=scores)
    record('summary',dict(columns=['residual','prior','context','prior_context'],yes=yes,no=no,
        fit=[int((y>0).sum()),int((y<0).sum())],roots=len(np.unique(fam[use])),excluded=len(names),selected=len(idx)))
compare()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
