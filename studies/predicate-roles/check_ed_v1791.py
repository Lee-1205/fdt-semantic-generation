"""V1791. Fit disjoint argument statistics by dictionary meaning with all panel object roots withheld"""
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
    assert free>82*2**30+512*2**20+12*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==40 and plan['solve_cap']==0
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
from collections import defaultdict,Counter
import re,zipfile
lex=read(1096,'roots');idx={w:i for i,w in enumerate(lex)}
bad=set(read(1787,'exclude'));assert len(bad)==116
trans=read(942,'translation');g=read(1094,'grammar')
nom={w for w in lex if 'n' in g['known'].get(w,[])}
sense=defaultdict(set);words=defaultdict(set)
for key,values in trans.items():
    w=key.split('%')[0]
    if '%2:'in key and len(values)==1 and w in idx:
        t=values[0];sense[idx[w]].add(t);words[t].add(idx[w])
# Count each definition once per sense, irrespective of its number of names.
bags=[Counter() for _ in range(4)]
freq=Counter();rejected=0;aligned=0;ambiguous=0
with zipfile.ZipFile(loc(898,'wordnet31.zip'))as z:
    for row,line in enumerate(z.read('wordnet31/data.verb').decode().splitlines()):
        if row%1024==0:tick()
        if not line[:8].isdigit():continue
        head,text=line.split('|',1)
        p=head.split();links=set()
        for j in range(4,4+2*int(p[3],16),2):
            k=p[j].lower()+'%2:'+p[1]+':%02d::'%int(p[j+1],16)
            if k in trans and len(trans[k])==1:links.add(trans[k][0])
        if len(links)!=1:
            ambiguous+=1;continue
        t=next(iter(links))
        if t not in words:continue
        aligned+=1
        for j,s in enumerate(text.lower().split('"')):
            terms=re.findall('[a-z]+',s)
            a=[idx.get(g['forms'].get(w+'|NNS',w),-1) for w in terms]
            if set(a)&bad or {idx.get(w,-1)for w in terms}&bad:
                rejected+=1;continue
            for v in a:
                if v>=0 and v not in words[t] and lex[v] in nom and len(lex[v])>2:
                    bags[j%2][t,v]+=1
                    freq[v]+=1
tick()
m=dict(load(1752,'scoring'));goal=load(1752,'answers')['goal']
# A first lexical noun to the right is weak supervision. Drop the entire
# window on any held object, and stop at intervening verbal positions.
for index,name in enumerate(['fit','gloss'],2):
    a=dict(load(1775,name));ids=a['idx'];wt=a['wt']
    labels=m['h'][goal] if index==2 else load(1757,'gloss')['h']
    keep=~np.isin(ids,list(bad)).any(1)
    gain=wt[:,6:]*np.arange(1,7)**.65
    noun=gain>.9;verb=(gain>.3)&(gain<.45)
    first=np.argmax(noun,1)
    use=noun.any(1)&keep&~(verb&(np.arange(6)<first[:,None])).any(1)
    for i in np.flatnonzero(use):
        v=ids[i,6+first[i]];t=labels[i]
        if v>=0 and t in words and v not in words[t]:bags[index][t,v]+=1
    tick()
link=dict(load(1732,'link'))
keep=~np.isin(link['obj'],list(bad))
v,u,count=[link[k][keep]for k in ['v','obj','f']]
matrix=np.array(sorted((a,b) for a,ys in sense.items()for b in ys),'i')
assert len(np.unique(matrix,axis=0))==len(matrix)
observations=np.asarray([(j,t,i,c)for j,bank in enumerate(bags)for (t,i),c in sorted(bank.items())],'i')
assert not set(observations[:,2])&bad and not set(u)&bad
save('observed',pairs=matrix,samples=observations,v=v,obj=u,count=count)
record('inventory',dict(verb_types=len(sense),sense_types=len(words),entries=len(matrix),aligned=aligned,
    ambiguous=ambiguous,blocked_clauses=rejected,held=len(bad),arcs=len(v),mass=int(count.sum()),
    uses=[sum(c.values())for c in bags],unique=[len(c)for c in bags]))
tick()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
