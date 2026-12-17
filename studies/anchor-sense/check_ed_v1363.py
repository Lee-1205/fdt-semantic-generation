"""V1363. Fine classifications within coarse classes, log frequency strata, sensitivity excluding quantity and the three largest broad categories."""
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
    assert free>105*2**30+1*2**20,('disk',free)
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
# Conditional randomization: preserve broad category AND frequency bin to score fine classes.
q=dict(load(1096,'model'));r=read(1096,'roots');z=load(900,'split')
lex=read(900,'keys');rev={x:i for i,x in enumerate(lex['vocab'])}
ids=np.array([rev.get(w,1)for w in r]);tag=z['ix'][ids,0];parent=z['parent'][tag]
ok=(z['weight'][ids,0]>.999)&(tag>=40)
k=np.flatnonzero(ok);revk=np.full(len(r),-1,'i');revk[k]=np.arange(len(k))
freq=np.floor(np.log2(q['counts'][k])).astype('i')
pos=np.array([lex['classes'][c][0]for c in parent[k]])
coarse=parent[k];fine=tag[k];m=load(1362,'edges')
def randomized(level,cats):
    tick()
    bucket=np.unique(np.column_stack((freq,level)),axis=0,return_inverse=True)[1].ravel()
    groups=[np.flatnonzero(bucket==j) for j in np.unique(bucket)]
    rng=np.random.default_rng(1363)
    y=np.tile(cats,(500,1))
    for g in groups:
        if len(g)>1:
            for u in y[1:]:u[g]=rng.permutation(u[g])
    return y
def test(labels,a,b,c):
    tick()
    seen=np.bincount(a,minlength=1024)
    wt=1./seen[a]/(seen>0).sum()
    allscore=np.zeros(len(labels))
    for i in range(0,len(labels),20):
        guard()
        u=labels[i:i+20]
        allscore[i:i+20]=((u[:,b]==u[:,c])*wt[None,:]).sum(1)
    real=allscore[0];null=allscore[1:]
    return dict(n=len(a),anchors=int((seen>0).sum()),words=int(len(np.unique(np.r_[b,c]))),
        percent=100*float(real),ref=100*float(null.mean()),null95=(np.percentile(null,[2.5,97.5])*100).tolist(),
        p=float((allscore>=real-1e-12).mean()))
detail={}
same=randomized(coarse,fine)
for name in ['prior','residual']:
    h,b,c=m[name+'_edges']
    assert np.all(ok[b]&ok[c])
    cross=q['train'][b]!=q['train'][c]
    i,j=revk[b],revk[c];eq=coarse[i]==coarse[j]
    result={}
    for part,mask in [('fine',eq),('fine_across',eq&cross)]:
        result[part]=test(same,h[mask],i[mask],j[mask])
    for part,ban in [('minus_quantity',['n.QUANTITY']),('minus_four',['n.QUANTITY','n.PERSON','n.LOCATION','n.ARTIFACT'])]:
        good=~np.isin(np.array(lex['classes'])[coarse],ban)
        broad=randomized((pos=='v').astype(int)+2*good,coarse)
        keep=good[i]&good[j]
        result[part]=test(broad,h[keep],i[keep],j[keep])
    detail[name]=result
record('conditional',detail)
# Full preselected anchor examples; no annotated subset filter.
C=load(1165,'codes');A=q['soft'];cols=np.argpartition(-A,23,axis=1)[:,:24]
rows=np.arange(len(A))[:,None];P=np.zeros_like(A);P[rows,cols]=A[rows,cols]
R=np.zeros_like(A);R[rows,C['address']]=C['mass']
out={}
for n,V in [('prior',P),('residual',R)]:
    tick()
    out[n]={str(ix):[r[u]for u in np.argsort(-V[:,ix],kind='stable')[:12] if V[u,ix]>0]for ix in (341,692,937,1009)}
record('local',out)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
