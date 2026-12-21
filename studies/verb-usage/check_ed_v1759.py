"""V1759. Test dictionary fallback and shared representations at every numerical dev position"""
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
    assert free>82*2**30+512*2**20+8*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==140 and plan['solve_cap']==0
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
from context_verb_ed_v1752 import features,addresses
from usage_ed_v1754 import unit,view,slices
def main():
    M=dict(load(1758,'bank'));z=dict(load(1100,'dev'));B=load(1113,'bank')['B'];b=dict(load(1355,'boundaries'))
    g=addresses(z,M,tick);p=np.flatnonzero(g>=0)
    X=features(z,b['o'],p,B,tick).astype('f2').astype('f')
    doc=b['doc'][np.searchsorted(b['o'],p,side='right')-1]
    A=view(X,M['mu'][0],'joint')
    methods=['common','natural','prior','combined','cross','shuffled','cue','no_c','form','backoff','calibrated','cross_swap','cue_swap']
    o=M['o'];output=np.full((len(p),len(methods)),-1,'i')
    peer=np.arange(len(p))
    for k,u in enumerate(slices(g[p])):
        if k%50==0:tick()
        if not len(u):continue
        for i in np.unique(z['mark'][p[u]]):
            w=u[z['mark'][p[u]]==i]
            peer[w]=np.roll(w,len(w)//2)
        a,l=o[k:k+2];sl=slice(a,l)
        n,h=M['counts'][sl].T
        natural=n.sum()>0
        prior=np.log(n+.35*h+.05)
        # Where no annotated natural senses exist use gloss activity for frequency only.
        freq=np.log(np.where(n>0,n,1.e-8)) if natural else np.log(h)
        def set_col(name,score):
            output[u,methods.index(name)]=a+score.argmax(-1)
        set_col('common',freq)
        set_col('prior',prior)
        for key in ['combined','cross','shuffled']:
            match=A[u]@M[key][sl].T
            set_col(key,prior+5*match)
        old=freq+5*(A[u]@M['natural'][sl].T) if natural else freq
        set_col('natural',old)
        cross=A[u]@M['cross'][sl].T
        set_col('backoff',old if natural else prior+5*cross)
        # Conservative natural priority, soft backoff for rare roots.
        mix=np.minimum(1.,n/8.)[None,:]
        set_col('calibrated',np.log(n+.10*h+.05)+5*(mix*(A[u]@M['natural'][sl].T)+(1-mix)*cross))
        for key,cols in [('cue',slice(0,96)),('no_c',slice(96,None)),('form',slice(288,None))]:
            set_col(key,prior+5*unit(A[u,cols])@M[key][sl].T)
        set_col('cross_swap',prior+5*A[peer[u]]@M['cross'][sl].T)
        altered=X[u].copy();altered[:,:96]=X[peer[u],:96]
        set_col('cue_swap',prior+5*view(altered,M['mu'][0],'joint')@M['cross'][sl].T)
    assert np.all((output>=o[g[p],None])&(output<o[g[p]+1,None]))
    assert np.array_equal(np.sort(peer),np.arange(len(p)))
    save('result',pos=p,pred=output,group=g[p],peer=peer,doc=doc)
    record('protocol',dict(methods=methods,primary='backoff',second='cross',sites=len(p),controls=int(sum(peer!=np.arange(len(p))))))
main()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
