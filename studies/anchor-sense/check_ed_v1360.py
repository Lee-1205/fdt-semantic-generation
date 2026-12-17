"""V1360. Post-hoc same-spelling sense contrast. Equal spelling weight and paired bootstrap. No model calls."""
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
    assert free>105*2**30+3*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==14 and plan['solve_cap']==0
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
p=dict(load(1359,'pred'));old=dict(load(1233,'pred'));sc=dict(load(1104,'score'))
assert np.array_equal(p['swap'],old['swap'])
meta=dict(load(1100,'dev_audit'));f=meta['family'];forms=meta['surface']
trip=load('915b','contrasts')['triples'];t=sc['at'][trip];docs=sc['doc'][trip]
assert (forms[t]==forms[t[:,0:1]]).all() and (np.diff(np.sort(docs),axis=1)>0).all()
hist=dict(load(1235,'items'))
good=(f[t[:,0]]>=0)&(f[t]==f[t[:,0:1]]).all(1)
with load(1100,'dev')as z:
    for k in ('p','pw','mark'):
        x=z[k][t].reshape(len(t),3,-1)
        good&=(x==x[:,:1]).all((1,2))
assert good.sum()==6568 and np.array_equal(good,hist['fixed'])
trained=dict(load(1354,'audit'))
excluded=good&~np.isin(f[t[:,0]],trained['family'])&~np.isin(forms[t[:,0]],trained['surface'])
held=good&sc['withheld'][trip].all(1)
o=load(1355,'boundaries')['o'];d=load(1355,'boundaries')['doc']
s=np.searchsorted(o,np.unique(t),side='right')-1
v={}
for j,(i,r)in enumerate(zip(np.unique(t),s)):
    if j%1024==0:guard()
    l=r
    while l>max(0,r-2)and d[l-1]==d[r]:l-=1
    v[i]=set(f[o[l]:o[r+1]])-{-1,f[i]}
common=np.array([(len(v[i]&v[j]),len(v[i]&v[k]))for i,j,k in t])
scores={k:hist[k]for k in ('context','original','overlap')}
def unit(z):return z/np.maximum(1.e-7,np.linalg.norm(z,axis=1,keepdims=True))
for kind in ('true','near','sentence','doc','sign'):
    tick()
    i,j,k=(old if kind=='true' else p)[kind+'_code'][t.T].astype('f')
    diff=(unit(i)*(unit(j)-unit(k))).sum(1)
    scores[kind]=np.where(abs(diff)<=1.e-6,.5,diff>0)
assert np.array_equal(scores['true'],hist['true'])
scores['wide_overlap']=np.where(common[:,0]==common[:,1],.5,common[:,0]>common[:,1])
rng=np.random.default_rng(1360);results={}
groups=dict(all=t[:,0]>=0,fixed=good,excluded=excluded,trained=good&~excluded,held=held,
            no_match=good&(hist['common'].max(1)==0),equal=good&(common[:,0]==common[:,1]),
            none=good&(common.max(1)==0),held_none=held&(common.max(1)==0))
for k,g in groups.items():
    tick()
    word,ix,cnt=np.unique(forms[t[g,0]],return_inverse=True,return_counts=True)
    if not len(cnt):continue
    mu={key:np.bincount(ix.ravel(),weights=y[g])/cnt for key,y in scores.items()}
    b=rng.integers(0,len(cnt),(3000,len(cnt)))
    def delta(r):
        return [float(r.mean()*100)]+(np.quantile(r[b].mean(1),[.025,.975])*100).tolist()
    results[k]=dict(n=int(g.sum()),words=len(word),roots=len(np.unique(f[t[g,0]])),
        macro={key:float(z.mean()*100)for key,z in mu.items()},
        micro={key:float(z[g].mean()*100)for key,z in scores.items()},
        contrasts={a+'_'+c:delta(mu[a]-mu[c])for a,c in [('doc','near'),('sentence','near'),('doc','sign'),('doc','sentence'),('doc','true'),('doc','context')]},
        doc=delta(mu['doc']))
record('semantic',results);save('per_item',**scores,**groups,wide=common)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
