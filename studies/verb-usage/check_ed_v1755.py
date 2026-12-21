"""V1755. Map induced usages to training-only meanings, then compare to one centroid per meaning and permutations"""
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
    assert free>82*2**30+512*2**20+5*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==370 and plan['solve_cap']==0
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
from usage_ed_v1754 import view,slices,unit
def fit():
    x=dict(load(1752,'observations'));f=x['group'];y=load(1752,'answers')['goal'];o=load(1752,'bank')['o']
    d=dict(load(1753,'observations'));g=d['group']
    assert not set(x['doc'])&set(d['doc'])
    X=x['X'].astype('f');Z=d['X'].astype('f')
    A=slices(f);D=slices(g)
    assert len(D)==len(A)
    rng=np.random.default_rng(1755)
    methods=['common','joint','context','no_c','mark','flanks','sum_only','shuffled','within_form',
        'cue_swap','patient_swap','supervised','supervised_context','supervised_no_c','supervised_mark','supervised_flanks']
    out=np.full((len(g),len(methods)),-1,'i');assign={}
    def set_pred(m,ix,p):out[ix,methods.index(m)]=p
    form=X[:,288:298].argmax(1)
    null=y.copy();within=y.copy()
    for i,idx in enumerate(A):
        if i%100==0:guard()
        null[idx]=rng.permutation(y[idx])
        for tag in np.unique(form[idx]):
            w=idx[form[idx]==tag]
            within[w]=rng.permutation(y[w])
    # Same predicted verb and inflection. Rotate by half a block.
    peer=np.arange(len(g))
    for ix in D:
        for k in np.unique(Z[ix,288:298].argmax(1)):
            q=ix[Z[ix,288:298].argmax(1)==k];peer[q]=np.roll(q,len(q)//2)
    assert np.array_equal(g,g[peer])and np.array_equal(Z[:,288:298],Z[peer,288:298])
    for name in ['joint','context','no_c','mark','flanks','sum_only']:
        M=dict(load(1754,name))
        train=view(X,M['mu'],name);dev=view(Z,M['mu'],name)
        if name=='joint':
            swap=Z.copy();swap[:,:96]=Z[peer,:96]
            swap_c=view(swap,M['mu'],name)
            swap=Z.copy();swap[:,192:288]=Z[peer,192:288]
            swap_p=view(swap,M['mu'],name)
        cluster=np.full(len(g),-1,'i')
        for k,(t,u)in enumerate(zip(A,D)):
            if k%32==0:tick()
            if not len(u):continue
            l,r=o[k:k+2];a,b=M['o'][k:k+2]
            prior=np.bincount(y[t]-l,minlength=r-l)
            log=np.log(prior)
            if name=='joint':set_pred('common',u,l+prior.argmax())
            # One center per annotated sense. Unit-normalized evidence plus training frequency.
            if 'supervised_'+name in methods or name=='joint':
                h=np.zeros((r-l,train.shape[1]),'f')
                np.add.at(h,y[t]-l,train[t])
                score=dev[u]@unit(h).T
                set_pred('supervised'if name=='joint'else 'supervised_'+name,u,l+np.argmax(log+5*score,axis=1))
            def estimate(labels,vals,method):
                counts=np.zeros((b-a,r-l),'f')
                np.add.at(counts,(M['training'][t]-a,labels[t]-l),1)
                # Cluster evidence is smoothed by three draws from the root's training prior.
                counts+=3*prior/prior.sum()
                H=vals[u]@M['center'][a:b].T
                pick=H.argmax(1);p=l+counts[pick].argmax(1)
                set_pred(method,u,p)
                return pick+a
            cluster[u]=estimate(y,dev,name)
            if name=='joint':
                estimate(null,dev,'shuffled');estimate(within,dev,'within_form')
                estimate(y,swap_c,'cue_swap');estimate(y,swap_p,'patient_swap')
        assert (cluster>=0).all();assign[name]=cluster
    assert np.all((out>=o[g,None])&(out<o[g+1,None]))
    save('results',pred=out,donor=peer,**assign)
    record('protocol',dict(methods=methods,primary='joint',conditional='within_form',dev_docs=len(set(d['doc'])),
        shuffled=int(sum(null!=y)),conditional_changes=int(sum(within!=y)),moved=int(sum(peer!=np.arange(len(peer))))))
fit()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
