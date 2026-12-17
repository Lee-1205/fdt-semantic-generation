"""V1256. Rank all English outputs on the previously defined 4264 positions after verifying the top predictions. Audit full context exchange."""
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
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30+3*2**20 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==16 and plan['solve_cap']==0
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



from apply_ed_v1249 import logits as score
from product_ed_v1232 import weights
def run():
    X=load(1107,'dev')['X']
    A=load(1105,'diagnostic');a,b=A['a'],A['b']
    assert len(a)==2800 and np.array_equal(X[a,:201],X[b,:201])
    ind,inv=np.unique(np.r_[a,b],return_inverse=True);i,j=inv.reshape(2,-1)
    assert len(ind)==4264
    R=dict(load(1242,'read'));B=dict(load(1231,'basis'));K=dict(load(1248,'model'))
    W=load(1232,'matrix')
    def call(x):
        h=score(x,B,weights(),W['true'],W['true_b'],R,K,guard)
        return dict(base=h['base'],joint=h['joint'],document=h['document'],novel=h['novel'])
    pred=load(1255,'pred');m=pred['missing'][ind]
    assert np.array_equal(m[i],m[j]) and np.all(m>=0)
    z={k:np.empty((len(ind),1662),'f')for k in ['base','joint','document','novel']}
    for t in range(0,len(ind),512):
        sl=slice(t,t+512)
        for k,q in call(X[ind[sl]]).items():z[k][sl]=q
    for k,v0 in z.items():
        guard()
        saved=np.concatenate([load(h,'pred')[k]for h in (1250,1251,1252)])[ind]
        assert np.isfinite(v0).all() and np.array_equal(saved,v0.argmax(1))
    z['coverage']=np.where(m[:,None]==0,z['document'],z['novel'])
    assert np.array_equal(z['coverage'].argmax(1),pred['coverage'][ind])
    z['shift']=z['coverage'].copy()
    # The same numerical prior and grammar are held fixed. Exchanging all
    # contextual coordinates in a pair makes the two complete inputs cross.
    assert np.array_equal(X[ind[i],:201],X[ind[j],:201])
    ix=np.arange(len(a))[:128]
    h=X[a[ix]].copy();h[:,201:]=X[b[ix],201:]
    q=call(h)
    assert np.array_equal(np.where(m[i[ix],None]==0,q['document'],q['novel']).argmax(1),pred['coverage'][b[ix]])
    del z['shift']
    logits=z

    s=load(1104,'score');Y=np.full(len(X),-1,'i');Y[s['at']]=s['reference']
    u,v=Y[a],Y[b]
    assert np.all((u!=v)&(u>=0)&(v>=0))
    F=load(1100,'dev_audit')['family'];T=load(1101,'targets')
    roots=load(1100,'fit_audit')['family'][T['at']]
    known=set(zip(roots,T['y']))
    both=np.array([(r,x)in known and(r,y)in known for r,x,y in zip(F[a],u,v)])
    held=~np.isin(F[a],roots)
    assert both.sum()==1752 and held.sum()==865 and not (both&held).any()
    out={}
    for k,z in logits.items():
        guard()
        d1=z[i,u]-z[i,v];d2=z[j,u]-z[j,v]
        both_pref=(d1>0)&(d2<0);aligned=d1>d2
        rank=1+(z>z[np.arange(len(ind)),Y[ind],None]).sum(1)
        worst=np.maximum(rank[i],rank[j])
        assert not np.any((worst==1)&~both_pref)
        table={}
        for label,m in [('all',a>=0),('both_targets',both),('excluded',held),('other',~both&~held)]:
            rr=np.unique(np.r_[i[m],j[m]])
            assert np.array_equal(aligned[m],((z[i[m],u[m]]-z[i[m],v[m]])>(z[j[m],u[m]]-z[j[m],v[m]])))
            ok=both_pref&m
            table[label]=dict(n=int(m.sum()),sites=len(rr),median_true_rank=float(np.median(rank[rr])),
                both_top={str(t):int(((worst<=t)&m).sum())for t in (1,5,10,50,100)},
                both_prefer=int(ok.sum()),relative_direction=int((aligned&m).sum()),ties=int(((d1==d2)&m).sum()),
                equal_preference=int((((d1>0)==(d2>0))&m).sum()),both_reversed=int(((d1<0)&(d2>0)&m).sum()),
                correct_direction_outside_top10=int((ok&(worst>10)).sum()))
        out[k]=table
    record('rank',out)
run()


guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=16,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
