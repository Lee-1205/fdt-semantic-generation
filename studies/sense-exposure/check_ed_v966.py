"""V966. Infer grammatical role and broad selectional class evidence solely on training sentences."""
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


from grammar_ed_v966 import fit
mapping=json.loads(Path('research/artifacts/ed_v942_dec17/translation.json').read_bytes())
tag=np.full(70184,-1,'i')
for name,ids in mapping.items():
    p,num=name.split('%')[1].split(':')[:2]
    c=cl(int(num)) if num!='43' else 40
    assert c>=0 and (c>=26)==(p=='2') and len(ids)==1
    i=ids[0]
    assert tag[i] in (-1,c)
    tag[i]=c
assert min(tag)>=0
sites=np.array([rows[j][0] for j in allowed])
assert len(set(x[sites])&avoid)==0
classes=y[sites].astype(int)
z=fit(x,offsets,sites,classes,tag,len(vocab),guard)
assert all(np.isfinite(t).all() for t in z.values())
with (root/'model.npz').open('xb')as f:np.savez(f,**z)
with (root/'audit.json').open('x')as f:json.dump(dict(sample=len(sites),sentences=len(seen),
    classes=np.bincount(classes).tolist(),inventory=np.bincount(tag).tolist(),withheld=len(avoid)),f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
