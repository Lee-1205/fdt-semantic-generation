"""V1544. Compute usage asymmetry per root using only historical corpus and grammar, no transaction or diagnostic inputs."""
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
    assert free>105*2**30+2*2**20,('disk',free)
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

def count():
    g=read(1094,'grammar')
    roots=read(1096,'roots');index={w:i for i,w in enumerate(roots)}
    vocab=read(900,'keys')['vocab'];tab={s:i for i,s in enumerate(vocab)}
    vmap=np.full(len(tab),-1,'i')
    for s in roots:
        if 'v'in g['known'].get(s,[]) and s in tab:
            for suff in (s+'s',s+'d' if s.endswith('e') else s+'ed',s.rstrip('e')+'ing'):
                if suff in tab and suff not in index:vmap[tab[suff]]=index[s]
            vmap[tab[s]]=index[s]
    for key,s in g['forms'].items():
        w,tag=key.split('|')
        if tag in ('VBD','VBZ','VBN','VBG','VBP') and w in tab and s in index and 'v'in g['known'].get(s,[]):vmap[tab[w]]=index[s]
    # Same two probes for every word, with explicit pronoun/name arguments only.
    person=set('me you him her us them whom'.split())
    for w,freq in g['seen'].items():
        if freq[g['tags'].index('NNP')]>=max(2,.8*sum(freq)):person.add(w)
    personmask=np.array([w in person for w in vocab])
    barriers=set('to from and or if when since before because with but that as at on in into not by after for where then'.split())
    barrier=np.array([w in barriers for w in vocab])
    unitrows=load(979,'rows')
    t=unitrows['x'];o=unitrows['o'];p=unitrows['part'];assert p.max()<95
    ways=np.zeros((len(roots),2,2),'i')
    for j,prep in enumerate(['from','to']):
        tick()
        pos=np.flatnonzero(t==tab[prep])
        sent=np.searchsorted(o,pos,side='right')-1
        ok=(pos+1<o[sent+1])&(pos>=o[sent]+2)
        pos=pos[ok];sent=sent[ok]
        ok=personmask[t[pos+1]]
        unused=np.ones(len(pos),bool)
        for distance in range(2,6):
            tick()
            idx=pos-distance
            ok&=(idx>=o[sent])&~barrier[t[idx+1]]
            ids=vmap[t[idx]]
            hit=ok&unused&(ids>=0)
            np.add.at(ways,(ids[hit],j,(p[sent[hit]]>=48).astype('i')),1)
            unused[hit]=False
    save('usage',hist=ways)
    record('report',dict(sentences=len(p),tokens=len(t),parties=len(person),roots=len(index),count=ways.sum((0,2)).tolist()))
count()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
