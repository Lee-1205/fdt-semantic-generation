"""V1790. Transfer frozen flank classifier to paired sentences and record predicted grammatical patients"""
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
    assert free>82*2**30+512*2**20+7*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==425 and plan['solve_cap']==0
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
from context_verb_ed_v1768 import features,addresses
from windows_ed_v1775 import window
from posterior_ed_v1761 import columns
from morph_ed_v1094 import TARGET
from components_ed_v1096 import unit

def collect(v,H,p):
    tags=read(1094,'grammar')['tags']
    z=dict(load(v,'states'));sites=dict(load(v+1,'inspect'))
    ix=sites['sites'];edits=sites['repairs'];a=np.flatnonzero(edits>=0)
    with load(v,'options')as options:
        for dst,src in [('p','membership'),('pw','weight')]:z[dst][a]=options[src][a,edits[a]]
    z['mark']=np.array([1+TARGET.index(t)if t in TARGET else 0 for t in tags])[z['g']]
    vocab=dict(p=p['membership'],pw=p['weight'])
    word=addresses(z,vocab,tick)
    valid=load(v+1,'packet')['valid']
    verb=ix[:,1];patient=ix[:,2]
    assert ((verb[valid]>=z['o'][:-1][valid])&(verb[valid]<z['o'][1:][valid])).all()
    src=np.where(valid,word[verb],-1);obj=np.where(valid,word[patient],-1)
    k=addresses(z,H,tick)[verb]
    good=np.flatnonzero(valid&(src>=0)&(obj>=0)&(k>=0))
    B=load(1113,'bank')['B']
    X=features(z,z['o'],verb[good],B,tick).astype('f2').astype('f')
    idx,wt=window(z,z['o'],verb[good],vocab,tick)
    return src,obj,k[good],good,X,idx,wt


def prepare():
    m=load(1758,'scoring');H=dict(load(1761,'decoder'))
    o=H['o'];n=o[-1]
    lookup={pair:j for j,pair in enumerate(zip(m['f'],m['h']))}
    gloss=load(1757,'gloss')
    gt=np.array([lookup[p]for p in zip(gloss['f'],gloss['h'])])
    nat=load(1752,'scoring')
    y=np.array([lookup[p]for p in zip(nat['f'],nat['h'])])[load(1752,'answers')['goal']]
    group=np.searchsorted(o,y,side='right')-1

    p=dict(load(1528,'vectors'))
    old,new=[collect(v,H,p) for v in [1734,1788]]
    src,obj,k,good,X,idx,wt=[np.concatenate([a,b+len(old[0]) if l==3 else b])for l,(a,b) in enumerate(zip(old,new))]
    F,begin,j,row,tags=columns(H,X,k,H['o'],tick)
    assert np.array_equal(m['f'][j[begin]],src[good])
    print('valid',len(good))
    basis=np.zeros((14098,1024),'f')
    np.add.at(basis,(np.arange(14097)[:,None],p['membership']),p['weight'].astype('f'))
    basis=unit(basis)
    windows={k:dict(load(1775,k))for k in ['fit','gloss']}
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

    windows['panel']=dict(idx=idx,wt=wt)
    extra=[]
    for side in [0,6]:
        zz=build('panel',side)
        for kind,labels in [('fit',y),('gloss',gt)]:
            train=build(kind,side);mu=train.mean(0)
            u=means(train,labels,mu);del train
            c=np.bincount(labels,minlength=n)[j]
            val=np.einsum('ij,ij->i',unit(zz-mu)[row],u[j]);del u
            extra.extend([val,val*(c>1),val*np.log1p(c)])
    e=np.column_stack(extra).astype('f')
    M=dict(load(1777,'weights'))
    A=F.copy();A[:,15:27]=e
    base=F@load(1764,'weights')['matrix'][0]
    repl=A@M['replace_standard'];add=np.column_stack([F,e])@M['add_standard']
    assert np.isfinite(add+base+repl).all()
    save('prior',src=src,obj=obj,good=good,entry=j,first=begin,row=row,h=m['h'][j],base=base,repl=repl,add=add)
    record('coverage',dict(all=len(src),valid=len(good),old=len(old[0]),skips=np.setdiff1d(np.arange(len(src)),good).tolist()))
prepare()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
