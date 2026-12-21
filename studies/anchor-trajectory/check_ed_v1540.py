"""V1540. Paired semantic controls at every dictionary step including the random dictionary and equal-query tests."""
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
    assert free>105*2**30+4*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==9 and plan['solve_cap']==0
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
# External classifications are exclusively post-hoc assessments. Neither identifiers nor labels train D.
q=dict(load(1096,'model'));r=read(1096,'roots')
z=load(900,'split');lex=read(900,'keys');rev={x:i for i,x in enumerate(lex['vocab'])}
ids=np.array([rev.get(w,1)for w in r]);tag=z['ix'][ids,0];parent=z['parent'][tag]
ok=(z['weight'][ids,0]>.999)&(tag>=40)
k=np.flatnonzero(ok)
assert len(k)==1655 and (~q['train'][k]).sum()==328
freq=np.floor(np.log2(q['counts'][k])).astype('i')
pos=np.array([lex['classes'][c][0]for c in parent[k]])
bucket=np.unique(np.column_stack([freq,(pos=='v').astype('i')]),axis=0,return_inverse=True)[1].ravel()
assert set(pos)==set('nv')
fine=tag[k];coarse=parent[k]
rng=np.random.default_rng(1362)
draw=np.stack([np.lexsort((rng.random(len(k)),bucket))[np.argsort(np.argsort(bucket,kind='stable'))]for _ in range(499)])
assert np.all(bucket[draw]==bucket[None,:])
perm=np.vstack([np.arange(len(k)),draw]);validtrain=q['train'][k]
def eligible(a,b):
    x,y=r[k[a]],r[k[b]]
    return x[:3]!=y[:3]and x not in y and y not in x
def evaluate(edges,where):
    h,i,j=edges
    pred=coarse[perm]
    num=np.bincount(h,minlength=1024)
    valid=num>0
    agg=np.zeros((500,1024))
    for s in range(0,500,10):
        guard()
        u=pred[s:s+10];bits=u[:,i]==u[:,j]
        for n,b in enumerate(bits):
            agg[s+n]=np.bincount(h,weights=b,minlength=1024)/np.maximum(num,1)
    vals=agg[:,valid].mean(1);calc=agg[1:,valid].mean(0)
    mu=vals[1:].mean()
    result=dict(anchors=int(valid.sum()),edges=len(i),unique=int(len(np.unique(i*len(k)+j))),
        eligible_words=int(np.unique(np.r_[i,j]).size),hit=float(vals[0]),ref=float(mu),
        null95=np.quantile(vals[1:],[.025,.975]).tolist(),p=float((vals>=vals[0]).mean()),
        above=int((agg[0,valid]>calc).sum()),ties=int((agg[0,valid]==calc).sum()))
    return result

from components_ed_v1096 import unit
def contrast(values):
    # Paired randomization by anchored label id, preserving frequency and noun/verb stratum.
    vals=np.array(values)
    return dict(observed=float(vals[0]),reference=float(vals[1:].mean()),null95=np.quantile(vals[1:],[.025,.975]).tolist(),p=float(np.mean(vals>=vals[0])))
def check():
    saved=load(1539,'replay')['D']
    assert np.array_equal(saved[-1],q['D'])
    curves=[]
    scores=[]
    fixed=[]
    freqtest=[]
    row=np.arange(len(k))
    for i,D in enumerate(saved):
        tick()
        # Raw geometry is already informed by the historical input representations at step 0.
        soft=unit(np.maximum(q['vec']@D.T-.12,0.))
        if i==8:assert np.array_equal(soft,q['soft'])
        p=soft[k]
        cut=np.argpartition(-p,23,axis=1)[:,:24]
        mat=np.zeros_like(p);mat[row[:,None],cut]=p[row[:,None],cut]
        top=np.argsort(-mat,axis=0,kind='stable')[:12].T
        h=[];x=[];y=[]
        for address,ix in enumerate(top):
            for n,u in enumerate(ix):
                if mat[u,address]<=0:break
                for v in ix[n+1:]:
                    if mat[v,address]>0 and eligible(u,v):
                        h.append(address);x.append(min(u,v));y.append(max(u,v))
        h,x,y=map(np.asarray,(h,x,y))
        if i==8:
            assert np.array_equal(np.array([h,k[x],k[y]]),load(1362,'edges')['prior_edges'])
        c=(validtrain[x]!=validtrain[y])
        obs=evaluate((h,x,y),'all')
        mix=evaluate((h[c],x[c],y[c]),'mixed')
        den=np.bincount(h,minlength=1024)
        w=1./den[h]/(den>0).sum()
        shuf=coarse[perm]
        trace=[]
        for l in range(0,500,25):
            guard();group=shuf[l:l+25]
            trace.extend(((group[:,x]==group[:,y])@w).tolist())
        scores.append(trace)
        assert abs(obs['hit']-trace[0])<1e-10
        # Fixed 328 held-out queries. Compare each with 10 in-basis words at each time.
        q0=np.flatnonzero(~validtrain);c0=np.flatnonzero(validtrain)
        if not i:
            ok=np.array([[eligible(u,v) for v in c0]for u in q0])
        sims=(unit(mat[q0])@unit(mat[c0]).T)
        sims[~ok]=-2
        idx=np.argsort(-sims,axis=1,kind='stable')[:,:10]
        nn=c0[idx]
        assert (sims[np.arange(len(idx)),idx[:,-1]]>0).all()
        pred=(shuf[:,q0,None]==shuf[:,nn]).mean((1,2))
        freqtest.append((coarse[q0,None]==coarse[nn]).mean(1))
        fixed.append(pred)
        curves.append(dict(step=i,all=obs,mixed=mix,held_top10=contrast(pred)))
    s=np.array(scores);v=np.array(fixed);r0=np.array(freqtest)
    def diff(w):
        return dict(total=contrast(w[8]-w[0]),late=contrast(w[8]-w[4]),last=contrast(w[8]-w[7]))
    save('series',anchor=s,nearest=v,word=r0,query=k[q0])
    record('results',dict(points=curves,comparison=dict(anchor=diff(s),nearest=diff(v))))
check()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
