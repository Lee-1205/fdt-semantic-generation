"""V1732. Train-only contiguous expression inventory with explicit object column"""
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
    assert free>82*2**30+512*2**20+14*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==95 and plan['solve_cap']==0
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
import inspect
inspect.signature(save).bind('link',v=None,obj=None,f=None)
inspect.signature(record).bind('inventory',{})
def collect():
    # Train-only Tatoeba sequences. Derive left verb and likely object counts without a query or pair index.
    from collections import Counter
    import re
    L=read(1096,'roots');idx={w:j for j,w in enumerate(L)};g=read(1094,'grammar')
    vocab=read(900,'keys')['vocab'];x=load(979,'rows');xx=x['x'];off=x['o']
    assert len(xx)==14613664 and len(off)==1788209 and x['part'].max()<95
    def lookup(w,k):
        if k=='n':tags=['NNS','NN']
        else:tags=['VBD','VBN','VBG','VBZ','VB','VBP']
        for tag in tags:
            if (base:=g['forms'].get(w+'|'+tag))in idx and k in g['known'].get(base,[]):return idx[base]
        if w in idx and k in g['known'].get(w,[]):return idx[w]
        return -1
    n=np.array([lookup(w,'n') for w in vocab],'i');v=np.array([lookup(w,'v') for w in vocab],'i')
    det=np.isin(vocab,'a the an your their its my her our his these this those that some many two three four five six seven eight nine ten'.split())
    left=np.isin(vocab,'i you we they to can could must should would will not did never he she who just also'.split())
    quality=np.array([w.endswith(('ed','ing'))for w in vocab])
    adj=np.array([w+'|JJ' in g['forms'] or bool(g['seen'].get(w,[0]*len(g['tags']))[g['tags'].index('JJ')]) for w in vocab])
    counter=Counter();stats=Counter()
    for j in range(0,len(off)-1,20000):
        tick()
        o=off[j:j+20001]
        words=xx[o[0]:o[-1]];sentence_start=np.repeat(o[:-1]-o[0],np.diff(o));stop=np.repeat(o[1:]-o[0],np.diff(o))
        k=np.flatnonzero(v[words]>=0)
        k=k[k+1<stop[k]]
        a=k+1;known=det[words[a]]
        yes=known|((k>sentence_start[k])&left[words[k-1]])|quality[words[k]]
        a=a+known.astype('i')
        a+=((a+1<stop[k])&known&adj[words[np.minimum(a,len(words)-1)]]&(n[words[np.minimum(a+1,len(words)-1)]]>=0))
        keep=(a<stop[k])&yes
        u=v[words[k[keep]]];b=n[words[a[keep]]]
        ok=(b>=0)&(u!=b)
        counter.update((u[ok].astype('i8')*len(L)+b[ok]).tolist())
        stats['determiner']+=int(known[keep][ok].sum())
    k=np.array(sorted(counter));p=k//len(L);q=k%len(L);f=np.array([counter[int(i)]for i in k])
    assert np.all(p!=q)and f.sum()>50000
    save('link',v=p,obj=q,f=f)
    record('inventory',dict(heuristic=True,valid=int(f.sum()),pairs=len(k),verbs=len(set(p)),objects=len(set(q)),**stats))
collect()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
