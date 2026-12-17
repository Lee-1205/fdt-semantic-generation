"""V1258. Decompose paired score differences, removing one source of evidence at a time on the existing panel."""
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
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30+2*2**20 and not (root/'cpu_preflight_owned/STOP').exists()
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



from contrast_ed_v1245 import row_features
from product_ed_v1232 import weights,features
def run():
    X=load(1107,'dev')['X'];A=load(1105,'diagnostic')
    a,b=A['a'],A['b']
    ix,inv=np.unique(np.r_[a,b],return_inverse=True);i,j=inv.reshape(2,-1)
    X=X[ix];assert np.array_equal(X[i,:201],X[j,:201])
    M=load(1232,'matrix');Q=dict(load(1231,'basis'));R=load(1242,'read');K=load(1248,'model')
    U=load(1255,'pred')
    new=U['missing'][ix]!=0
    assert np.array_equal(new[i],new[j])
    wt=np.where(new[:,None],K['novel'],K['document'])
    D=R['D'];G=R['G'];fr=R['fr']
    # Reconstruct independent additive blocks, and ablate each before scoring.
    scores={k:[]for k in ('raw','calibration','frequency','grammar','prior','context')}
    for k in range(0,len(ix),512):
        guard();sl=slice(k,k+512)
        S=features(X[sl],Q,'true',weights())@M['true']+M['true_b']
        scores['raw'].append(S)
        z={key:np.zeros_like(S)for key in scores if key!='raw'}
        for t,W in enumerate(row_features(X[sl],D,G,fr,S)):
            key=['calibration','calibration','frequency','grammar','prior','prior','context','context','context','prior','prior'][t]
            z[key]+=wt[sl,t,None]*W
        for key in z:scores[key].append(z[key])
    z={k:np.vstack(v)for k,v in scores.items()}
    raw=z.pop('raw')
    for k in ('frequency','grammar','prior'):assert np.allclose(z[k][i],z[k][j],atol=2.e-6)
    score=sum(z.values())
    assert np.array_equal(score.argmax(1),U['coverage'][ix])
    assert np.array_equal(raw.argmax(1),load(1233,'pred')['true'][ix])
    sites=load(1104,'score')
    T=np.full(153559,-1);T[sites['at']]=sites['reference']
    u=T[a];v=T[b]
    gold=T[ix]
    known=load(1100,'fit_audit')['family'][load(1101,'targets')['at']]
    held=~np.isin(A['root'],known)
    def row(s):
        pred=s.argmax(1)
        success=(pred[i]==u)&(pred[j]==v)
        left=s[i,u]-s[i,v];right=s[j,v]-s[j,u]
        def one(m):
            at=np.unique(np.r_[i[m],j[m]])
            return dict(n=int(m.sum()),both=int(success[m].sum()),prefer=int(((left>0)&(right>0)&m).sum()),
             changed=int(((pred[i]!=pred[j])&m).sum()),sites=len(at),hits=int((pred[at]==gold[at]).sum()))
        return dict(excluded=one(held),seen=one(~held)),success
    orig,y0=row(raw);actual,y1=row(score)
    losses=np.flatnonzero(held&y0&~y1)
    assert len(losses)==2
    stat=dict(raw=orig,coverage=actual)
    ablate={}
    for k in z:
        guard()
        q,s=row(score-z[k]);stat['no_'+k]=q
        ablate[k]=int(s[losses].sum())
    def margins(q):
        return np.stack([q[i,u]-q[i,v],q[j,v]-q[j,u]],axis=1)[losses]
    means={k:margins(q).mean(0).tolist()for k,q in dict(raw=raw,combined=score,**z).items()}
    assert np.allclose(sum(margins(q)for q in z.values()),margins(score),atol=2e-6)
    record('decomposition',dict(panels=stat,lost=len(losses),recovered=ablate,mean_margins=means))
run()

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=9,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
