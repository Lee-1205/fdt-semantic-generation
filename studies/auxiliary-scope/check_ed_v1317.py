"""V1317. Train finite auxiliary and person readout from EWT TRAIN only. Separate spelling style from root."""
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
    assert free>108*2**30+1*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==1 and plan['solve_cap']==0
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
from collections import Counter,defaultdict
from residual_ed_v1165 import project
from auxiliary_ed_v1317 import flat
def load_grammar():
    words=read(1093,'train_words');gold=read(1093,'train_tags')
    g=read(1094,'grammar')
    a=load(1113,'train');o=a['o'];tags=np.asarray(g['tags'])[a['g']]
    t=load(1144,'train')['target']
    rel=np.asarray(read(1144,'classes')['rel'])[t[:,3]]
    assert len(o)==len(words)+1 and np.array_equal(np.diff(o),list(map(len,words)))
    w=[flat(x)for line in words for x in line];raw=[p for row in gold for p in row]
    assert len(raw)==len(rel)==len(tags)==len(w)==177184
    roots=read(1096,'roots')
    keys={x:i for i,x in enumerate(roots)}
    groups=defaultdict(Counter);surfaces=defaultdict(Counter);forms=defaultdict(Counter)
    subjects=defaultdict(list)
    gov=t[:,2]+np.repeat(o[:-1],np.diff(o))
    for j in np.flatnonzero(rel=='nsubj'):subjects[gov[j]].append(j)
    prev={};decisions=Counter()
    for j in np.flatnonzero(rel=='aux'):
        u=gov[j];word=w[j];r,b=raw[j];r=r.lower()
        if r not in keys or not word.isascii()or tags[j]not in ('MD','VB','VBP','VBD','VBZ','VBG','VBN'):continue
        if not word.strip("'").isalpha() or word.count("'")>1:continue
        short=int(word.startswith("'"))
        obs='|'.join([word,str(tags[j])])
        m=r+'|'+b
        groups[obs][m]+=1;groups[obs+'|'+tags[u]][m]+=1
        subject=subjects[u]
        subj=w[subject[0]] if len(subject)==1 and tags[subject[0]]=='PRP' else None
        base=m+'|'+str(short)
        surfaces[base][word]+=1
        if subj and subj in keys:surfaces[base+'|'+subj][word]+=1
        if not short and j+1<len(w) and w[j+1]=="n't":forms[m][word]+=1
        decisions[r]+=1
    def votes(hist,threshold,support):
        return {k:[v,n,sum(c.values())] for k,c in hist.items()for v,n in c.most_common(1) if n>=support and n>=threshold*sum(c.values())}
    shared=votes(groups,.89,3)
    form=votes(surfaces,.72,2)
    negative=votes(forms,.72,4)
    # Ambiguous surface+tag: never fall back to a majority ignoring a strong conflicting construction.
    for k,c in groups.items():
        if k.count('|')==1 and len(c)>1 and sorted(c.values())[-2]>=3:shared.pop(k,None)
    stems=sorted({p[0].split('|')[0]for p in shared.values()})
    pron=sorted({k.split('|')[-1]for k in form if k.count('|')==3})
    idx=[keys[w]for w in stems+pron]
    code=load(1165,'codes');tick()
    table=project(code['address'][idx],code['mass'][idx],load(1113,'bank')['B'],guard)
    assert np.max(np.abs(table@table.T-np.eye(len(table))))<.99 and np.isfinite(table).all()
    save('table',root=table[:len(stems)],pron=table[len(stems):])
    record('map',dict(index=shared,root=stems,tags=g['tags']))
    record('reader',dict(root=stems,pron=pron,inflect=form,negative=negative,tags=g['tags']))
    record('report',dict(rows=len(o)-1,aux_count=int((rel=='aux').sum()),used=sum(decisions.values()),roots=len(stems),pronouns=len(pron),surfaces=len(form),negative=negative,aliases=len(shared)))
load_grammar()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
