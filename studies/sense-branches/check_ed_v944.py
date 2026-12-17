"""V944. Supervised comparison only. Folded sufficient statistics, no stored sentences."""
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

from usage_ed_v944 import compile_counts,V
A=Path('research/artifacts')
mapping=json.loads((A/'ed_v942_dec17/translation.json').read_bytes())
train=np.array([i for i in allowed if rows[i][5]+'%'+rows[i][6] in mapping])
targets=np.array([mapping[rows[i][5]+'%'+rows[i][6]][0] for i in train],np.int64)
sites=np.array([rows[i][0]for i in train])
f=np.load(A/'ed_v913_dec17/fit.npz')
assert len(vocab)==V and np.array_equal(sites,f['positions'][train])
assert sites.max()<len(x) and len(set(sites))==len(sites)
K=f['features'][train,64:224].astype('f')
z=compile_counts(x,offsets,sites,targets,K,guard)
assert all(np.isfinite(q).all() for q in z.values())
assert z['size'].sum()==len(train) and z['key'].dtype==np.int64
words=np.unique(x[sites])
assert not set(words)&avoid
with (root/'usage.npz').open('xb')as f:np.savez(f,**z)
with (root/'audit.json').open('x')as f:json.dump(dict(sentences=len(seen),tags=len(rows),allowed=len(allowed),mapped=len(train),
    unique=int((z['size']>0).sum()),singleton=int((z['size']==1).sum()),joint=len(z['key']),
    spellings=words.tolist(),docs=sorted(set(rows[i][1]for i in train)),
    lemma=sorted(set(rows[i][5]for i in train))),f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
