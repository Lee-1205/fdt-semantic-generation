"""V1354. Reconstruct training document boundaries and restrict triplets to identical grammar, root, coarse class and form, preserving withheld families."""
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
    assert free>105*2**30+9*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==2 and plan['solve_cap']==0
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
from collections import defaultdict,Counter
import re,zipfile
N=Path('research/artifacts/ed_v900_dec17')
d=json.loads((N/'keys.json').read_bytes())
vocab=d['vocab'];lookup={v:i for i,v in enumerate(vocab)}
z=np.load(N/'split.npz');offsets=z['offsets'][:28889]
x=z['ids'][:offsets[-1]];y=z['labels'][:offsets[-1]]
sc=zipfile.ZipFile('research/artifacts/ed_v898_dec17/semcor.zip')
def cl(num):
    if num==3:return 14
    if 4<=num<=17:return num-4
    if 18<=num<=42:return num-3
    return -1
def valid(x):return x.isascii()and x.isalpha()and len(x)>=2
def held(s):return int(hashlib.sha256(('899:'+s).encode()).hexdigest(),16)%5==0
def words(txt):return re.findall('[a-z]+|[0-9]+|[^a-z0-9\\s]',txt.lower().replace('_',' '))
def norm(t):return ' '.join(t)

src={tuple(x[l:r]):i for i,(l,r)in enumerate(zip(offsets,offsets[1:]))}
assert len(src)==28888
seen=set();rows=[];overlaps=0;owners=np.full(28888,-1,"i")
for i,fn in enumerate(d['documents']):
    if held(fn):continue
    guard()
    data=sc.read(fn).decode('latin1')
    for si,s in enumerate(re.findall(r'<s\s[^>]+>(.*?)</s>',data,re.S)):
        ts=[];ys=[]
        for attr,word in re.findall(r'<(?:wf|punc)([^>]*)>([^<]*)</(?:wf|punc)>',s):
            bits=words(word)
            attrs=dict(re.findall('([a-z]+)="([^"]*)"',attr))
            g=re.search(r'lexsn="([12]):(\d\d):[^"; ]*"',attr)
            if g and len(bits)==1 and valid(bits[0]) and 'wnsn="0"'not in attr and cl(int(g[2]))>=0:
                ys.append([len(ts),cl(int(g[2])),attrs['lemma'],attrs['lexsn'],attrs.get('pos','')])
            ts+=bits
        if not ys or len(ts)>100:continue
        j=src.get(tuple(lookup.get(t,1)for t in ts))
        if j is None:continue
        if j in seen:overlaps+=1;continue
        seen.add(j);owners[j]=i
        for p,c,l,sn,pos in ys:
            k=int(offsets[j])+p
            assert y[k]==c and vocab[x[k]]==ts[p]
            rows.append((k,i,j,int(x[k]),c,l,sn,pos))
assert len(seen)==28888 and len(rows)==130460
rows.sort()
assert np.array_equal(np.flatnonzero(y>=0),np.array(rows,dtype=object)[:,0].astype(int))
# Withhold by lemma, and exclude all overlapping surfaces from fitting as targets too.
def reserve(lemma):
    return int(hashlib.sha256(('sense923:'+lemma).encode()).hexdigest(),16)%5==0
avoid={w for _,_,_,w,_,l,_,_ in rows if reserve(l)}
allowed=[j for j,(_,_,_,w,_,l,_,_)in enumerate(rows) if w not in avoid and not reserve(l)]

tick()
assert (owners>=0).all()and (owners[1:]>=owners[:-1]).all()
assert len(set(owners))==286 and all(not held(d['documents'][i])for i in set(owners))
raw=read(923,'train_audit');order=load(923,'schedule')['triples']
ix=np.load(loc(923,'positions.npy'),allow_pickle=False)
assert order.shape==(6,32660,3) and len(ix)==34437
by={rows[j][0]:list(rows[j])for j in allowed}
assert [by[k]for k in ix]==raw['used'] and np.array_equal(ix,np.unique(ix))
ids=[np.array(col) for col in zip(*raw['used'])]
_,doc,sent,w,cl0,lem,sn,pos=ids
assert np.array_equal(owners[sent],doc) and not set(w)&avoid
assert not any(reserve(k)for k in set(lem))
def match(a):return (a[order]==a[order[:,:,:1]]).all(2)
assert all(match(k).all()for k in [w,cl0,lem])
i,j,k=order.transpose(2,0,1)
assert np.all((doc[i]!=doc[j])&(doc[i]!=doc[k])&(doc[j]!=doc[k])&(sn[i]==sn[j])&(sn[i]!=sn[k]))
meta=load(1100,'fit_audit');family=meta['family'][ix];B=load(1096,'model')['train']
z=load(1100,'fit')
safe=(family>=0)&B[family]
safe&=~np.isin(w,w[~safe])
valid=safe[order].all(2)&match(family)&match(pos)&match(z['mark'][ix])
t=np.unique(order[valid],axis=0)
assert valid.sum()==109599 and t.shape==(98094,3)
idx,back=np.unique(t,return_inverse=True)
sites=ix[idx];trip=back.reshape(-1,3).astype('i')
center=trip[:,0]
for key in ('p','pw','mark'):
    guard();v=z[key][sites]
    for j in (1,2):assert np.array_equal(v[center],v[trip[:,j]])
tick()
# Precisely matched null supervision, reuse all three sites, shuffle signs only.
rng=np.random.default_rng(1354)
flip=rng.random(len(trip))<.5
control=trip.copy();control[flip]=trip[flip][:,[0,2,1]]
u,m,count=np.unique(w[idx][center],return_inverse=True,return_counts=True)
weight=1./np.sqrt(count[m]);weight/=weight.mean()
assert len(sites)==23822 and len(u)==1149 and np.all(weight>0)
assert not np.isin(family[idx],np.flatnonzero(~B)).any()
save('boundaries',o=offsets,doc=owners)
save('objective',site=sites,trip=trip,control=control,weight=weight)
save('audit',surface=w[idx],family=family[idx],doc=doc[idx],sentence=sent[idx])
record('stats',dict(instances=int(valid.sum()),distinct=len(trip),swaps=int(flip.sum()),roots=len(set(family[idx])),words=len(u),all_used_words=len(set(w[idx])),sites=len(sites),centers=len(np.unique(center)),train_docs=len(set(owners)),used_docs=len(set(doc[idx])),epoch_counts=valid.sum(1).tolist()))

assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
