"""V923: fit-only occurrence records and a held-lemma split. No held document read."""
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
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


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
seen=set();rows=[];overlaps=0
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
        seen.add(j)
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
# Every eligible query sees a positive AND a negative in two other documents.
g=defaultdict(list)
for j in allowed:
    _,_,_,w,c,l,sn,_=rows[j];g[w,c,l].append(j)
bygroup=[]
for key,members in sorted(g.items()):
    docs=defaultdict(set);part=defaultdict(list)
    for j in members:
        sn=rows[j][6];docs[sn].add(rows[j][1]);part[sn].append(j)
    if len(docs)<2:continue
    for sn,group in part.items():
        if len(docs[sn])<2:continue
        others=set().union(*(u for t,u in docs.items() if t!=sn))
        for i in group:
            doc=rows[i][1]
            if any(others-{doc,b}for b in docs[sn]-{doc}):bygroup.append(i)
assert not set(rows[i][3] for i in bygroup)&avoid
# Randomize alternatives each epoch, column order is supervised and never a feature.
D=np.array([r[1]for r in rows]);codes={v:i for i,v in enumerate(sorted({r[6]for r in rows}))}
T=np.array([codes[r[6]]for r in rows])
pos=defaultdict(list);neg=defaultdict(list)
for key,members in sorted(g.items()):
    if len({rows[i][6]for i in members})<2:continue
    u=np.array(members)
    for sn in np.unique(T[u]):
        pos[key,sn]=u[T[u]==sn];neg[key,sn]=u[T[u]!=sn]
def triplet(i,rg):
    k,doc,_,w,c,l,sn,_=rows[i]
    key=(w,c,l),T[i];u=pos[key];v=neg[key]
    for _ in range(12):
        p=u[rg.integers(len(u))];b=v[rg.integers(len(v))]
        if len({doc,D[p],D[b]})==3:return (i,p,b)
    for p in u[D[u]!=doc]:
        ok=np.flatnonzero((D[v]!=doc)&(D[v]!=D[p]))
        if len(ok):return (i,p,v[ok[rg.integers(len(ok))]])
    raise AssertionError()
order=[]
for epoch in range(6):
    guard()
    rg=np.random.default_rng(923+epoch)
    batch=np.array([triplet(i,rg)for i in rg.permutation(bygroup)],'i')
    i,j,k=batch.T
    assert ((D[i]!=D[j])&(D[i]!=D[k])&(D[j]!=D[k])&(T[i]==T[j])&(T[i]!=T[k])).all()
    order.append(batch)
order=np.stack(order)
q=np.unique(order)
mapping=np.full(len(rows),-1,'i');mapping[q]=np.arange(len(q))
# No surface or lemma id in the triple order file. Semantic supervision via column ordering.
with (root/'schedule.npz').open('xb')as f:np.savez(f,triples=mapping[order])
with (root/'positions.npy').open('xb')as f:np.save(f,np.array([rows[i][0]for i in q],dtype='i'))
with (root/'train_audit.json').open('x')as f:json.dump(dict(used=[rows[i]for i in q],reserve_forms=sorted(avoid),docs=sorted(set(D.tolist()))),f)
stats=dict(eligible=len(bygroup),used=len(q),lemmas=len(set(rows[i][5]for i in q)),types=len(set(rows[i][3]for i in q)),docs=len(set(D.tolist())),unique_sentences=len(seen),repeated=overlaps,ordered=list(order.shape),max_group=max(map(len,g.values())))
with (root/'stats.json').open('x')as f:json.dump(stats,f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,full_shapes=True,frozen=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start,stats=stats)))
print('CPU_PREFLIGHT_PASS')
