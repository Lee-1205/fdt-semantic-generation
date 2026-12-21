"""V1780. Same root repeats, training-frequency blocked derangement of the fuzzy dictionary"""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==670 and plan['solve_cap']==0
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
from components_ed_v1096 import unit
from posterior_ed_v1761 import expand
def prepare():
    m=load(1758,'scoring');H=dict(load(1761,'decoder'))
    o=H['o'];n=o[-1]
    lookup={pair:j for j,pair in enumerate(zip(m['f'],m['h']))}
    gloss=load(1757,'gloss')
    gt=np.array([lookup[p]for p in zip(gloss['f'],gloss['h'])])
    nat=load(1752,'scoring')
    y=np.array([lookup[p]for p in zip(nat['f'],nat['h'])])[load(1752,'answers')['goal']]
    group=np.searchsorted(o,y,side='right')-1
    fold=load(1761,'split')['fold']
    query=load(1762,'decision')
    p=load(1528,'vectors')
    basis=np.zeros((14098,1024),'f')
    np.add.at(basis,(np.arange(14097)[:,None],p['membership']),p['weight'].astype('f'))
    basis=unit(basis)
    windows={k:dict(load(1775,k))for k in ['fit','gloss','dev']}
    count=np.bincount(np.concatenate([windows[k]['idx'].ravel()+1 for k in ('fit','gloss')]),minlength=len(basis))[1:]
    rng=np.random.default_rng(1780)
    order=np.lexsort([rng.random(len(count)),count])
    ids=np.arange(len(count))
    for block in np.array_split(order,110):
        ids[block]=np.roll(block,int(rng.integers(1,len(block))))
    assert np.array_equal(np.sort(ids),np.arange(len(ids))) and not (ids==np.arange(len(ids))).any()
    basis[:-1]=basis[ids]
    save('permutation',ids=ids,count=count)
    def build(name,side):
        a=windows[name];n0=len(a['idx'])
        f=np.zeros((n0,1024),'f')
        for i in range(0,n0,1536):
            tick();r=slice(i,i+1536)
            for j in range(side,side+6):
                f[r]+=basis[a['idx'][r,j]]*a['wt'][r,j,None]
            f[r]=unit(f[r])
        return f
    def means(X,t,mu):
        c=np.zeros((n,1024),'f')
        for i in range(0,len(X),4096):
            tick();r=slice(i,i+4096)
            np.add.at(c,t[r],unit(X[r]-mu))
        return unit(c)
    def align(X,t,g,split):
        row,index,b=expand(g,o)
        if split==5:assert np.array_equal(b,query['begin'])
        else:assert np.array_equal(index[b+t-o[g]],t)
        result=[]
        for bank,key in [(nat_bank,'natural_count'),(gloss_bank,'gloss_count')]:
            v=np.zeros(len(row),'f')
            for j in range(0,len(row),1024):
                if j%16384==0:tick()
                r=slice(j,j+1024)
                v[r]=np.einsum('ij,ij->i',X[row[r]],bank[index[r]])
            count=(np.bincount(y[fit],minlength=n)if key=='natural_count'else H[key])[index]
            result.extend([v,v*(count>1),v*np.log1p(count)])
        return np.column_stack(result).astype('f')
    out={}
    for side,name in [(0,'left'),(6,'right')]:
        train=build('fit',side);dev=build('dev',side);aux=build('gloss',side)
        gloss_bank=means(aux,gt,aux.mean(0));del aux
        scores=[]
        for i in range(6):
            fit=fold!=i
            mu=train[fit].mean(0)
            nat_bank=means(train[fit],y[fit],mu)
            if i<5:scores.append(align(unit(train[~fit]-mu),y[~fit],group[~fit],i))
            else:out[name+'_dev']=align(unit(dev-mu),None,query['group'],i)
        out[name+'_train']=np.vstack(scores)
        del train,dev,nat_bank,gloss_bank
    assert all(np.isfinite(u).all()for u in out.values())
    save('sides',**out)
prepare()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
