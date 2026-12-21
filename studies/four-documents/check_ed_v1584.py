"""V1584. Preselect four-document contrasts, with no context channel, predictions or calibration results."""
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
    sample=watch.check()
    assert sample['peak_private']<1500*2**20 and sample['ram']>=10*2**30
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>102*2**30+512*2**20+4*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==90 and plan['solve_cap']==0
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

# This worker only chooses evaluation rows, before opening any context vectors.
from collections import defaultdict
from itertools import combinations
def make():
    prev=load('946c','choice');pos=prev['test'];gold=prev['gold']
    dep=load(1104,'score')
    assert np.array_equal(dep['at'],pos)
    o=load(1355,'boundaries')['o'];d=load(1355,'boundaries')['doc']
    doc=d[np.searchsorted(o,pos,side='right')-1]
    assert not set(doc)&set(load(1354,'boundaries')['doc'])
    y=read(900,'scoring')['test']
    lab=np.array([c for _,labels,_,_ in y for at,c in labels])
    assert np.array_equal(pos,[o[j]+i for j,(_,labels,_,_) in enumerate(y) for i,c in labels])
    meta=load(1100,'dev_audit')
    word=meta['surface'][pos];f=meta['family'];family=f[pos]
    z=load(1100,'dev')
    mark=z['mark'][pos];p=z['p'][pos];pw=z['pw'][pos]
    groups=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for i in np.flatnonzero((family>=0)&(word>1)&(gold>=0)&pw.any(1)):
        if i%256==0:guard()
        groups[word[i],family[i],mark[i],lab[i]][gold[i]][doc[i]].append(i)
    # One site per distinct document. Up to 16 quadruples per sense pair,
    # generated without inspecting semantic or contextual similarities.
    rng=np.random.default_rng(1584)
    rows=[];pair=[];used=0
    for j,(_,senses) in enumerate(sorted(groups.items())):
        if j%256==0:tick()
        for left,right in combinations(sorted(s for s,m in senses.items() if len(m)>=2),2):
            a,b=senses[left],senses[right]
            if len(set(a)|set(b))<4:continue
            # Reservoir sampling of distinct ordered doc-set assignments.
            reservoir=[];n=0
            for i,k in combinations(sorted(a),2):
                for l,r in combinations(sorted(set(b)-{i,k}),2):
                    n+=1
                    if n%4096==0:guard()
                    if n<=16:reservoir.append((i,k,l,r))
                    else:
                        ix=rng.integers(n)
                        if ix<16:reservoir[ix]=(i,k,l,r)
            if not reservoir:continue
            for i,k,l,r in reservoir:
                rows.append([rng.choice(a[i]),rng.choice(a[k]),rng.choice(b[l]),rng.choice(b[r])])
                pair.append(used)
            used+=1
    x=np.asarray(rows,'i')
    assert np.all(np.diff(np.sort(doc[x],1),axis=1)>0)
    for attr in (word,family,mark,p,pw,lab):assert np.all(attr[x]==attr[x[:,:1]])
    assert (gold[x[:,0]]==gold[x[:,1]]).all()and(gold[x[:,2]]==gold[x[:,3]]).all()and(gold[x[:,0]]!=gold[x[:,2]]).all()
    def unseen(a,b):return ~np.isin(family[x[:,0]],a)&~np.isin(word[x[:,0]],b)
    t=load(1354,'audit')
    held=unseen(t['family'],t['surface'])
    train=load(1100,'fit_audit');u=load(1101,'targets')['at']
    unseen1231=unseen(train['family'][u],train['surface'][u])
    # Neighbors count all registered estimated roots, inclusive of function words.
    near={}
    for i in np.unique(x):
        j=pos[i];s=np.searchsorted(o,j,'right')-1
        near[i]=set(f[max(o[s],j-5):min(o[s+1],j+6)])-{-1,f[j]}
    overlap=np.array([[len(near[a]&near[b])for a,b in combinations(q,2)]for q in x],'i2')
    equal=np.column_stack([overlap[:,i]+overlap[:,5-i]for i in range(3)])
    masks=dict(allrows=np.ones(len(x),bool),held=held,unseen1231=unseen1231,
       both=held&unseen1231,noun=lab[x[:,0]]<26,verb=lab[x[:,0]]>=26,
       equal=(equal==equal[:,:1]).all(1),none=(overlap.max(1)==0))
    summary={k:[int(m.sum()),int(len(np.unique(np.array(pair)[m]))),int(len(np.unique(word[x[m,0]]))),int(len(np.unique(family[x[m,0]])))]for k,m in masks.items()}
    save('groups',quad=x,word=word[x[:,0]],pair=np.asarray(pair),overlap=overlap,positions=pos,**masks)
    record('allocation',dict(counts=summary,sites=len(np.unique(x)),docs=len(np.unique(doc[x])),
       protocol='One equal spelling, predicted root, morphology, Kp and coarse label, two senses, four documents. Main: equal weight per spelling over equal weight per sense pair, award 1/k for k tied maxima at tolerance 1e-6. Compare frozen and fitted versus matched shuffled. Use train contrasts only to fit the new metric; design has seen prior dev.'))
make()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
