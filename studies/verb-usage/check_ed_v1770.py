"""V1770. Joint argument and posterior evidence across all eligible lexical readings"""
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
    assert free>82*2**30+512*2**20+6*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==120 and plan['solve_cap']==0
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
from posterior_ed_v1761 import columns
from morph_ed_v1094 import TARGET
from components_ed_v1096 import unit
from collections import defaultdict
def decide():
    tags=read(1094,'grammar')['tags']
    with load(1734,'states')as packet:
        z={k:packet[k]for k in ['p','pw','o','C','g']}
    with load(1735,'inspect')as locs:
        verb=locs['sites'][:,1]
        edits=locs['repairs']
    assert np.all((verb>=z['o'][:-1])&(verb<z['o'][1:]))
    rows=np.flatnonzero(edits>=0)
    with load(1734,'options')as options:
        for dst,src in [('p','membership'),('pw','weight')]:
            z[dst][rows]=options[src][rows,edits[rows]]
    marks=np.array([1+TARGET.index(t)if t in TARGET else 0 for t in tags])
    z['mark']=marks[z['g']]
    H=dict(load(1761,'decoder'));k=addresses(z,H,tick)[verb]
    assert (k>=0).all()
    B=load(1113,'bank')['B']
    X=features(z,z['o'],verb,B,tick).astype('f2').astype('f')
    M=load(1764,'weights')['matrix']
    F,begin,j,row,tags=columns(H,X,k,H['o'],tick)
    n=H['natural_count'][j];h=H['gloss_count'][j]
    frequent=np.where(np.add.reduceat(n,begin)[row]>0,n,h)

    logit=F@M[0]
    mass=np.exp(logit-np.maximum.reduceat(logit,begin)[row])
    mass/=np.add.reduceat(mass,begin)[row]
    lex=read(1096,'roots');idx={w:v for v,w in enumerate(lex)}
    meta=read(942,'translation')
    sense=defaultdict(set);root_words=defaultdict(set)
    for word,match in meta.items():
        v=idx.get(word.split('%')[0],-1)
        if '%2:' in word and len(match)==1 and v>=0:
            t=match[0];sense[v].add(t);root_words[t].add(v)
    bank=load(1758,'scoring');f=bank['f'];h=bank['h']
    src=f[j[begin]]
    objsite=locs_patient()
    vectors=dict(load(1528,'vectors'))
    obj=addresses(z,dict(p=vectors['membership'],pw=vectors['weight']),tick)[objsite]
    assert (obj>=0).all()
    link=dict(load(1732,'link'))
    keep=~np.isin(link['obj'],obj)
    pred,patients,c=[link[name][keep] for name in ('v','obj','f')]
    N=len(lex)
    cf=np.bincount(pred,weights=c,minlength=N)
    df=np.bincount(patients,weights=c,minlength=N)
    assert not df[obj].any()
    assoc=np.log1p(c)*np.maximum(0.,np.log((c+.01)*c.sum()/((df[patients]+1)*(cf[pred]+1))))
    labels=[];ptr=[0];shared=[];strength=[];winner=[]
    for site,(v,t,sz)in enumerate(zip(src,begin,np.diff(H['o'])[k])):
        linked=set().union(*(root_words[l] for l in sense[v]))-{v}
        available=sorted(u for u in linked if cf[u]>0)
        prob=dict(zip(h[j[t:t+sz]],mass[t:t+sz]))
        top=max(prob,key=prob.get)
        for u in available:
            zset=sense[u]&sense[v]
            labels.append(u);shared.append(len(zset))
            strength.append(sum(prob.get(y,0.)for y in zset))
            winner.append(top in zset)
        ptr.append(len(labels))
    lengths=np.diff(ptr);assert lengths.min()>0
    owner=np.repeat(np.arange(len(src)),lengths)
    labels=np.array(labels);cover=np.array(strength)
    candidate=np.unique(labels)
    back=np.full(N,-1);back[candidate]=np.arange(len(candidate))
    ids=back[pred];take=ids>=0
    def score(C):
        tick()
        D=unit(C-(C.T@(df/df.sum())).astype('f'))
        out=np.zeros((len(candidate),D.shape[1]),'f')
        for begin_ in range(0,len(pred),4096):
            r=np.flatnonzero(take[begin_:begin_+4096])+begin_
            if len(r):
                tick()
                np.add.at(out,ids[r],D[patients[r]]*assoc[r,None].astype('f'))
        return D[obj]@unit(out).T
    membership=np.zeros((N,1024),'f')
    membership[np.arange(N)[:,None],vectors['membership']]=vectors['weight']
    P=score(vectors['prior']);A=score(membership)
    peer=np.arange(len(obj))^1
    assert np.array_equal(src,src[peer])
    exact=P[owner,back[labels]]
    fuzzy=A[owner,back[labels]]
    altered=A[peer[owner],back[labels]]
    # Standardize within the same verb. A common scaling is used for all contexts.
    def norm(s):
        first=ptr[:-1];avg=np.add.reduceat(s,first)/lengths
        Y=s-avg[owner]
        return Y/np.sqrt(1e-8+(np.add.reduceat(Y**2,first)/lengths)[owner])
    def best(cost):
        tick()
        loc=np.maximum.reduceat(cost,ptr[:-1])
        win=np.minimum.reduceat(np.where(cost==loc[owner],np.arange(len(labels)),len(labels)),ptr[:-1])
        return np.where(loc>-1e5,labels[win],-1)
    mix=norm(np.log(.01+cover))
    side=norm(fuzzy)
    selected=dict(prob=best(cover),hard=best(np.where(winner,fuzzy,-1e6)),prior=best(exact),
        membership=best(fuzzy),alternate=best(altered),joint=best(side+mix),
        shifted=best(norm(altered)+mix),light=best(side+.25*mix),prior_mix=best(norm(exact)+mix))
    assert np.array_equal(selected['membership'][peer],selected['alternate'])
    assert all((u!=src).all() for u in selected.values())
    save('links',ptr=np.array(ptr),labels=labels,cover=cover,winner=np.array(winner),src=src,obj=obj,
        mass=mass,entry=j,begin=begin,profile=fuzzy,prior=exact)
    save('selected',**selected)
    record('methods',dict(methods=list(selected),size=len(candidate),vocab=int((cf>0).sum()),
        excluded=len(np.unique(obj)),count=int(c.sum()),candidate_range=[int(lengths.min()),int(lengths.max())]))
def locs_patient():
    ix=load(1735,'inspect')['sites'][:,2]
    assert ix.min()>=0
    return ix
decide()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
