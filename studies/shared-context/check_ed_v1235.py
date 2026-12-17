"""V1235. Reproduce both saved files from V1234 before recording separate overlap counts and overlap decisions. Posthoc scoring. Distinguish between matching contextual senses and producing both English hypernyms. No inference."""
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
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==0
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



def run():
    p=dict(load(1233,'pred'));sc=dict(load(1104,'score'));y=sc['reference'];at=sc['at']
    v=read(1101,'vocab')
    assert np.array_equal(p['swap'],load(1103,'pred')['swap_index'])
    assert len(v)==1662
    preds={k:p[k]for k in ('true','switch','absent','random')}
    preds.update(signed=load(1109,'pred')['signed'],balanced=load(1111,'pred')['balanced'])
    assert all(len(x)==153559 and x.min()>=0 and x.max()<1662 for x in preds.values())
    doc=sc['doc'];assert len(set(doc))==66
    rng=np.random.default_rng(1234)
    def pct(x):return (np.quantile(x,[.025,.975])*100).tolist()
    def diff(x,b,group,draw):
        a=x.astype(float)-b
        tot=np.bincount(group,weights=a,minlength=66)
        n=np.bincount(group,minlength=66)
        den=n[draw].sum(1);t=tot[draw].sum(1)
        return dict(gain=int((a>0).sum()),loss=int((a<0).sum()),wins=int((tot>0).sum()),loss_docs=int((tot<0).sum()),
            ci=pct(t[den>0]/den[den>0]))
    draw=rng.integers(0,66,(4000,66))
    top={}
    for split in ('all','supported','ambiguous','fit_seen','withheld_supported','strict_novel_supported','unknown_input','swap_different'):
        guard();m=sc[split];b={k:q[at[m]]==y[m]for k,q in preds.items()}
        top[split]=dict(n=int(m.sum()),hits={k:int(t.sum())for k,t in b.items()},
            delta={k:diff(b['true'],q,doc[m],draw)for k,q in b.items()if k!='true'})
    assert top['all']['hits']['signed']==4068
    # Diagnostic directions only. The same pair in both directions counts twice.
    group=load(1105,'diagnostic');a,b=group['a'],group['b']
    assert np.array_equal(p['swap'][a],b)
    gold=np.full(153559,-1,'i');gold[at]=y
    assert np.all((gold[a]>=0)&(gold[b]>=0)&(gold[a]!=gold[b]))
    X=load(1107,'dev')['X'];assert np.array_equal(X[a,:201],X[b,:201])
    fit=load(1100,'fit_audit')['family'][load(1101,'targets')['at']]
    meta=dict(load(1100,'dev_audit'));f=meta['family']
    assert np.array_equal(f[a],group['root'])
    seen=np.isin(f[a],fit);forms=meta['surface']
    pairs={};detail=[]
    for name,mask in [('all',a>=0),('seen',seen),('excluded',~seen),('equal_spelling',forms[a]==forms[b])]:
        left=a[mask];right=b[mask];d=np.unique(np.sort(np.column_stack([left,right]),axis=1),axis=0)
        both={k:(q[left]==gold[left])&(q[right]==gold[right])for k,q in preds.items()}
        pairs[name]=dict(n=len(left),unique_pairs=len(d),unique_sites=len(np.unique(d)),roots=len(np.unique(f[left])),
            hits={k:int(t.sum())for k,t in both.items()},
            matched_roots={k:len(np.unique(f[left][t]))for k,t in both.items()},
            distinct={k:int((q[left]!=q[right]).sum())for k,q in preds.items()})
    allterms=read(900,'keys')['vocab']
    for i,(a0,b0)in enumerate(zip(a,b)):
        if preds['true'][a0]==gold[a0]and preds['true'][b0]==gold[b0]:
            detail.append(dict(sites=[int(a0),int(b0)],seen=bool(seen[i]),terms=[allterms[forms[k]]for k in (a0,b0)],
                answers=[v[gold[k]]for k in (a0,b0)],control=[v[preds['switch'][k]]for k in (a0,b0)]))
    # Similarity is scored independently of the English predictions.
    trip=load('915b','contrasts')['triples']
    assert np.array_equal(load('946c','choice')['test'],at)
    t=at[trip]
    assert np.all((doc[trip[:,0]]!=doc[trip[:,1]])&(doc[trip[:,1]]!=doc[trip[:,2]])&(doc[trip[:,0]]!=doc[trip[:,2]]))
    assert (forms[t]==forms[t[:,0:1]]).all()
    good=(f[t[:,0]]>=0)&(f[t]==f[t[:,0:1]]).all(1)
    with load(1100,'dev')as z:
        for k in ('p','pw','mark'):
            x=z[k][t].reshape(len(t),3,-1)
            good&=(x==x[:,:1]).all((1,2))
    assert good.sum()==6568 and np.array_equal(X[t[good,0],:201],X[t[good,2],:201])
    devel=load(900,'split')['offsets'][32229:];devel=devel-devel[0]
    near={}
    for pos in np.unique(t):
        j=np.searchsorted(devel,pos,side='right')-1
        near[pos]=set(f[max(devel[j],pos-5):min(devel[j+1],pos+6)])-{-1,f[pos]}
    overlap=np.array([(len(near[i]&near[j]),len(near[i]&near[k]))for i,j,k in t])
    examples=load(1230,'pairs')['train'][:,0]
    exposed=fit[np.unique(examples)]
    scores={}
    for method,q in [('context',X[:,201:297]),('order',X[:,393:489]),('original',X[:,201:]),('true',p['true_code']),('random',p['random_code'])]:
        guard()
        i,j,k=q[t.T].astype('f')
        def unit(z):return z/np.maximum(1.e-7,np.linalg.norm(z,axis=1,keepdims=True))
        m=(unit(i)*(unit(j)-unit(k))).sum(1)
        scores[method]=np.where(abs(m)<=1.e-6,.5,m>0)
    scores['overlap']=np.where(overlap[:,0]==overlap[:,1],.5,overlap[:,0]>overlap[:,1])
    senses={}
    for name,g in [('all',t[:,0]>=0),('fixed',good),('equal_overlap',good&(overlap[:,0]==overlap[:,1])),
        ('zero_overlap',good&(overlap.max(1)==0)),('fit_contrast',good&np.isin(f[t[:,0]],exposed)),
        ('no_contrast',good&~np.isin(f[t[:,0]],exposed)),('unseen_output',good&~np.isin(f[t[:,0]],fit)),
        ('withheld_basis',good&sc['withheld'][trip].all(1)),('withheld_no_overlap',good&sc['withheld'][trip].all(1)&(overlap.max(1)==0))]:
        guard()
        word,ix,cnt=np.unique(forms[t[g,0]],return_inverse=True,return_counts=True)
        if len(word)==0:continue
        val={k:np.bincount(ix,weights=r[g])/cnt for k,r in scores.items()}
        group=rng.integers(0,len(word),(3000,len(word)))
        stats={k:dict(macro=float(a.mean()),micro=float(scores[k][g].mean()),
                    ci=pct(a[group].mean(1)),diff_true=pct((val['true']-a)[group].mean(1))) for k,a in val.items()}
        senses[name]=dict(n=int(g.sum()),words=len(word),values=stats)
    record('readout',dict(english=top,pairs=pairs,similarity=senses))
    record('local_examples',detail)
    for n in ('local_examples','readout'):assert sha(root/(n+'.json'))==sha(loc(1234,n+'.json'))
    save('items',fixed=good,common=overlap,**scores)
run()

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
