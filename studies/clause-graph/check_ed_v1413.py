"""V1413. Apply V1409 policy to the held grammar challenge. No references."""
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
    assert free>105*2**30+4*2**20,('disk',free)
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
from residual_ed_v1165 import project
from morph_ed_v1094 import propose
from collections import Counter
g=read(1094,'grammar');roots=read(1096,'roots');index={w:i for i,w in enumerate(roots)}
codes=dict(load(1165,'codes'));basis=load(1113,'bank')['B']
info=read(1408,'fit');axis=load(1408,'axis')['P'][0]
classes=read(1144,'classes')['rel']
def encode(name,lines):
    words=[v.lower().replace('\u2019',"'")for row in lines for v in row]
    a=dict(load(1412,name+'_trusted_audit'));z=dict(load(1412,name+'_semantic'))
    o=np.r_[0,np.cumsum(list(map(len,lines)))]
    u=dict(load(1412,name+'_trusted_audit'));tags=np.array(g['tags'])[u['tags']]
    rel=np.array(classes)[u['rel']]
    assert np.array_equal(o,load(1412,name+'_routing')['o'])
    m=len(a['h']);kind=np.zeros(m,'i1');deny=np.zeros((m,192),'f')
    # Typed grammatical adjuncts: connector, coordinator, determiner, qualifier and referent.
    link=np.zeros((m,5,192),'f');suppress=np.zeros(len(z['kind']),bool)
    touched=np.full(m,-1,'i')
    def vector(k):
        token=propose(words[k],tags[k],g)
        if token not in index:return np.zeros(192,'f')
        j=index[token]
        return project(codes['address'][[j]],codes['mass'][[j]],basis,guard)[0]
    tick()
    for i,(row,l,v,r)in enumerate(a['h']):
        if i%128==0:guard()
        s=np.searchsorted(o,v,side='right')-1
        lo,hi=o[s:s+2]
        b,e=z['offset'][i:i+2];at=a['site'][b:e]
        if not lo<=l<v<r<hi:continue
        p=-1
        if v+1<r and words[v+1]in info['short']and tags[v].startswith('VB')and tags[v+1]=='RB' and tags[v+2] in ('DT','PRP$')and v+1 not in at and not z['neg'][b:e].any():
            kind[i]=1;p=v+1
        # Negation on a subordinate predicate after a parenthesis or comma.
        elif l>=lo+3 and tags[l-3]in ('-LRB-',',') and words[l-2]=='not'and words[l-1]in info['marks'] and rel[l-1]=='mark'and u['parent'][l-1]+u['o'][row]==v and l-2 not in at:
            p=l-2;kind[i]=2;link[i,0]=vector(l-1)
        else:
            for j in range(b+3,e):
                k=a['site'][j]
                if not z['neg'][j] or words[k]!='not' or z['kind'][j]not in (15,16):continue
                if lo+2<=k<l and words[k-2:k]in info['fixed']:
                    link[i,0]=vector(k-2);link[i,1]=vector(k-1);kind[i]=3
                elif info['block']and k>r+1 and k+2<hi and tags[k-1]==',' and tags[k+1]=='DT' and rel[k+1]=='det':
                    # Retain the excluded noun phrase as a separate argument when fully representable.
                    q=int(u['o'][row]+u['parent'][k+1])
                    if q not in (k+2,k+3) or q>=hi or tags[q]!='NN' or (q==k+3 and rel[k+2] not in ('compound','amod')):continue
                    if q+1<hi and tags[q+1]not in ('.',',',':','-RRB-'):continue
                    link[i,2]=vector(k+1);link[i,4]=vector(q)
                    if q==k+3:link[i,3]=vector(k+2)
                    if not (link[i,2].any()and link[i,4].any()and (q==k+2 or link[i,3].any())):
                        link[i]=0;continue
                    kind[i]=4
                else:continue
                suppress[j]=True;p=k;break
        if p>=0:
            assert lo<=p<hi and kind[i]
            touched[i]=p;deny[i]=axis
            if kind[i]in (2,3):assert link[i,0].any()
            if kind[i]==3:assert link[i,1].any()
    tick()
    save(name+'_scope',kind=kind,deny=deny,link=link,suppress=suppress)
    save(name+'_audit',trigger=touched)
    return {str(k):v for k,v in Counter(kind.tolist()).items()}
record('stats',dict(scope=encode('scope',read(1411,'source'))))
from order_ed_v1155 import encode_modes
a=dict(load(1412,'scope_trusted_audit'));z=dict(load(1412,'scope_semantic'))
site=a['site'];off=z['offset'];owner=np.repeat(np.arange(len(off)-1),np.diff(off))
post=(z['kind']==20)&(site>site[off[owner]+2])
save('scope_grammar',post=post,level=load(1412,'scope_operator')['level'])
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')