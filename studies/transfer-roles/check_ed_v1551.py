"""V1551. Extract directional tendencies, argument profiles and coordination evidence from part below 85."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==10 and plan['solve_cap']==0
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
from components_ed_v1096 import unit
from morph_ed_v1094 import propose
def make():
    roots=read(1096,'roots');index={s:i for i,s in enumerate(roots)}
    vocab=read(900,'keys')['vocab'];tab={s:i for i,s in enumerate(vocab)}
    g=read(1094,'grammar');n=len(index)
    q=load(979,'rows');x=q['x'];o=q['o'];p=q['part']
    tr=p<85
    assert p.max()<95 and tr.any() and (~tr).any()
    vc=np.full(len(tab),-1,'i');nc=np.full_like(vc,-1);past=np.zeros(len(tab),'?')
    freq=np.bincount(x[np.repeat(tr,np.diff(o))],minlength=len(tab))
    for i,w in enumerate(vocab):
        if i%2000==0:guard()
        if not freq[i] or not w.isalpha():continue
        for tag in ('VBD','VBN','VBZ','VBG','VB'):
            if tag.startswith('VB') and tag!='VB'and not (w+'|'+tag in g['forms'] or (tag=='VBD'and (w.endswith('ed') or w+'|v'in g['irregular'])) or (tag=='VBZ'and w.endswith('s')) or (tag=='VBG'and w.endswith('ing'))):continue
            v=propose(w,tag,g)
            if v in index and 'v'in g['known'].get(v,[]):
                vc[i]=index[v];past[i]=tag in ('VBD','VBN') and w!=v;break
        v=propose(w,'NNS',g) if w.endswith('s') else w
        if v in index and 'n'in g['known'].get(v,[]):nc[i]=index[v]
    tick()
    def mask(group):return np.isin(np.arange(len(tab)),[tab[t] for t in group if t in tab])
    skip=mask('and or nor in when that this if while until but because not never before after although with at on for who he she we they it is am are has have had be been being was were can could get do did would will want going i of as so what how s d t m can may might'.split())
    particles=mask('from to'.split())
    party=mask('him her us them me you whom'.split()+[w for w,c in g['seen'].items()if c[g['tags'].index('NNP')]>=max(.8*sum(c),2)])
    det=mask('the a an my his her our your their its some one two three four five six seven eight nine ten this that these those many several any all more no another'.split())
    cc=mask('and or nor'.split())
    v=vc[x];t=nc[x]
    # Direction evidence and object distributions in predicate frames. No semantic labels.
    ways=np.zeros((n,2),'i')
    pp=np.flatnonzero(particles[x])
    s=np.searchsorted(o,pp,side='right')-1
    pp=pp[(pp+1<o[s+1])&tr[s]]
    s=np.searchsorted(o,pp,side='right')-1
    live=party[x[pp+1]]
    for d in range(2,6):
        tick()
        a=pp-d
        live&=(a>=o[s])&~skip[x[a+1]]&~particles[x[a+1]]
        m=live&(v[a]>=0)&~skip[x[a]]
        np.add.at(ways,(v[a[m]],(x[pp[m]]==tab['to']).astype('i')),1)
        live[m]=False
    # Accumulate the object(s) of likely finite lexical predicates. No string cache persists.

    a=np.flatnonzero(past[x]&~skip[x])
    s=np.searchsorted(o,a,side='right')-1
    a=a[tr[s]&(a+1<o[s+1])]
    s=np.searchsorted(o,a,side='right')-1
    j=a+1
    j+=((j+1<o[s+1])&party[x[j]]&det[x[np.minimum(j+1,len(x)-1)]]).astype('i')
    j+=((j+1<o[s+1])&det[x[j]]).astype('i')
    found=(t[j]>=0)&~skip[x[j]]&~party[x[j]]&~particles[x[j]]&~det[x[j]]
    i,j=v[a[found]],t[j[found]]
    ab,f=np.unique(i.astype('i8')*n+j,return_counts=True)
    rr,col=ab//n,ab%n
    term=np.bincount(j,minlength=n)
    val=np.sqrt(f*np.log1p(len(i)/(term[col]+1)))
    tick()
    # Symmetric coordination including in either order. Degree normalization via row norms.
    a=np.flatnonzero(cc[x]);s=np.searchsorted(o,a,side='right')-1
    a=a[tr[s]&(a>o[s])&(a+1<o[s+1])]
    i,j=v[a-1],v[a+1]
    m=(i>=0)&(j>=0)&(i!=j)&~skip[x[a-1]]&~skip[x[a+1]]
    i,j=i[m],j[m]
    both=np.r_[i.astype('i8')*n+j,j.astype('i8')*n+i]
    cd,weight=np.unique(both,return_counts=True)
    valid=np.flatnonzero(np.bincount(vc[vc>=0],minlength=n)>0)
    save('profiles',ids=valid,ways=ways,verb=vc,past=past,count=freq,
         a=rr.astype('i'),b=col.astype('i'),val=val.astype('f'),c=(cd//n).astype('i'),d=(cd%n).astype('i'),weight=weight.astype('f'))
    tick()
    record('report',dict(train_rows=int(tr.sum()),tokens=int(freq.sum()),verbs=len(valid),direction=ways.sum(0).tolist(),objects=len(ab),coordinates=len(cd)//2))
make()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
