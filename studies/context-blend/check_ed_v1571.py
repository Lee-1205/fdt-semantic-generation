"""V1571. Aggregate observed noun contexts and alternate forms from the two training sources only."""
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
    assert free>105*2**30+90*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==1000 and plan['solve_cap']==0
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

from collections import Counter,defaultdict
from read_ed_v1102 import unit
from combine_ed_v1097 import packet
from morph_ed_v1094 import propose
def build():
    v=read(1096,'roots');idx={w:i for i,w in enumerate(v)}
    voc=read(900,'keys')['vocab'];q=dict(load(1087,'train'));m=read(942,'translation')
    g=read(1094,'grammar');model=dict(load(1096,'model'))
    allowed=set();sign={};cats={}
    for k,l in m.items():
        if '%1:' not in k:continue
        a,num=k.split('%1:');x=int(num[:2])
        cat=14 if x==3 else x-4 if 4<=x<=17 else x-3
        h,=l
        cats[h]=cat
        sign[h]=int(cat in [1,2,9,13,17,18,24])-int(cat in [0,5,6,7,8,19,23])
        if a in idx:allowed.add((idx[a],h))
    n=int((q['src']<2).sum())
    assert n==386143 and not (q['src'][:n]>=2).any()
    o=q['o'][:-32];x=q['x'][:o[-1]];at=q['at'][:n];H=q['h'][:n]
    assert at[-1]<len(x)<=q['at'][n]
    norm={}
    for w in np.unique(x[at]):
        u=voc[w]
        norm[w]=(idx.get(u,-1),idx.get(propose(u,'NNS',g),-1) if u.endswith('s')else -1)
    support=defaultdict(Counter);use=[];F=[]
    for j,(w,h0)in enumerate(zip(x[at],H)):
        h=int(h0)
        if h not in sign:continue
        for f in norm[w]:
            if (f,h)in allowed:
                support[h][f]+=1
                use.append(j);F.append(f);break
    guard()
    pairs=sorted((f,h)for h,counts in support.items()for f in counts)
    ids={p:j for j,p in enumerate(pairs)}
    target=np.array([ids[f,h]for f,h in zip(F,H[use])])
    at=at[use]
    fam=model['address'][x].copy();fam[:677149]=load(1100,'fit_audit')['family']
    # Match the trained sign reader. Leave the target root out of each context.
    fam[at]=F
    S=np.zeros((len(pairs),96),'d');B=unit(model['D'][:,96:])
    for j in range(0,len(o)-1,6000):
        tick()
        off=o[j:j+6001];l,r=off[0],off[-1]
        ctx=packet(model,fam[l:r],off-l,guard)
        first,last=np.searchsorted(at,[l,r])
        for a in range(first,last,512):
            tick()
            t=slice(a,min(last,a+512));c=ctx[at[t]-l]
            u=unit(np.maximum(unit(c)@B.T-.12,0.))
            ix=np.argpartition(-u,23,axis=1)[:,:24];ix.sort(1)
            mass=np.take_along_axis(u,ix,axis=1).astype('f2').astype('f')
            np.add.at(S,target[t],unit(np.einsum('nk,nkd->nd',mass,B[ix])))
    fre=np.bincount(target,minlength=len(S));mu=S.sum(0)/len(at)
    f,h=np.array(pairs,'i').T
    assert np.array_equal(fre,[support[b][a]for a,b in pairs])
    Z=dict(load(1528,'vectors'));words,k=np.unique(f,return_counts=True)
    others=np.full(len(S),-1,'i')
    for j,(a,b)in enumerate(pairs):
        cand=sorted(((-cnt,v[r],r)for r,cnt in support[b].items()if r!=a))
        if cand:others[j]=cand[0][-1]
    valid=others>=0
    assert (others!=f).all()
    total=np.zeros((h.max()+1,96),'d');np.add.at(total,h,S);cnt=np.bincount(h,weights=fre)
    def normed(vec,n):return unit(vec-mu*n[:,None]).astype('f')
    vec=normed(total[h],cnt[h]);ind=normed(total[h]-S,cnt[h]-fre)
    out=Z['residual'][others].copy();out[~valid]=0
    assert np.isfinite(out).all() and np.isfinite(ind).all()
    tick()
    save('bank',key=Z['prior'][words],o=np.r_[0,k.cumsum()],center=mu.astype('f'),mass=fre,
         context=vec,cross=ind,valid=valid,out=out,sign=np.array([sign[b]for b in h],'i1'))
    save('audit',f=f,h=h,other=others,train=np.array(use,'i'),target=target.astype('i'),cat=np.array([cats[b]for b in h]))
    record('support',dict(words=len(words),multi=int((k>=2).sum()),senses=len(support),pairs=len(S),
        locations=len(use),sources=np.bincount(q['src'][use]).tolist(),valid=int(valid.sum()),
        alternative_multi=sum(int(ok>=2) for ok in np.bincount(f,weights=valid))))
build()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
