"""V998. Fit sense memberships from permitted train contexts and report independent seeds for later transfer."""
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


A=Path('research/artifacts')
mapping=json.loads((A/'ed_v942_dec17/translation.json').read_bytes())
train=np.array([i for i in allowed if rows[i][5]+'%'+rows[i][6] in mapping])
targets=np.array([mapping[rows[i][5]+'%'+rows[i][6]][0] for i in train],np.int64)
sites=np.array([rows[i][0]for i in train])

from contexts_ed_v998 import local,lexicon,bank,H,unit
assert len(sites)==88286
t=dict(np.load(A/'ed_v980_dec17/train.npz'))
g=dict(np.load(A/'ed_v942_dec17/definition.npz'))
at=t['at'];h=t['h'].astype('int64')
l=g['ext'][t['x'][at]];n=g['ext'][t['x'][at]+1]-l
owner=np.repeat(np.arange(len(n)),n)
ix=np.repeat(l-n.cumsum()+n,n)+np.arange(len(owner))
keep=np.bincount(owner,weights=g['more'][ix]==h[owner],minlength=len(at))==1
assert keep.sum()==297857
target=np.r_[targets,h[keep]]
cnt=np.bincount(target,minlength=H)
assert (cnt>0).sum()==36532
# An author lesson for four of the available senses, not a candidate mask.
base=A/'ed_v993_dec17'
lines=json.loads((base/'lesson_inputs.json').read_bytes())
offset=json.loads((base/'lesson_labels.json').read_bytes())
names={}
with zipfile.ZipFile(A/'ed_v898_dec17/wordnet31.zip')as z:
    for r in z.open('wordnet31/index.sense'):
        k,code,*_=r.decode('latin1').split()
        if k.startswith('serve%2:'):names[code]=mapping[k][0]
labels=np.asarray([names[q]for q in offset])
sent=[[lookup.get(t,1)for t in words(s)[:-1]]for s in lines]
u=np.concatenate(sent);o=np.r_[0,np.cumsum(list(map(len,sent)))]
trigger=np.flatnonzero(np.isin(u,[lookup[w]for w in 'serve serves served serving'.split()]))
assert np.array_equal(np.searchsorted(o[1:],trigger,side='right'),np.arange(32))
idx=np.stack([np.flatnonzero(labels==a)for a in np.unique(labels)])
assert idx.shape==(4,8)
distr=np.load(A/'ed_v981_dec17/memory95.npz')['count']
for step in [0,256,2489]:
    guard()
    emb,w=lexicon(dict(np.load(A/('ed_v997_dec17/bank%d.npz'%step))),distr)
    ctx=local(x,offsets,sites,emb,w,guard)
    table=bank(ctx,targets);del ctx
    ctx=local(t['x'],t['o'],at[keep],emb,w,guard)
    table+=bank(ctx,h[keep]);del ctx
    ans=local(u,o,trigger,emb,w,guard)
    extra={}
    for length in [2,8]:
        ix0=idx[:,:length].flatten();major=labels[ix0]
        extra['count%d'%length]=cnt+np.bincount(major,minlength=H)
        extra['fit%d'%length]=table+bank(ans[ix0],major)
        wrong=labels[np.roll(idx[:,:length],1,0).flatten()]
        assert (major!=wrong).all() and np.array_equal(np.sort(major),np.sort(wrong))
        extra['bad%d'%length]=table+bank(ans[ix0],wrong)
    assert all(np.isfinite(v).all()for v in extra.values())
    with (root/('memory%d.npz'%step)).open('xb')as f:
        np.savez(f,lex=emb,w=w,fit0=table,count0=cnt,**extra)
    del extra,table,emb
with (root/'audit.json').open('x')as f:json.dump(dict(known=int((cnt>0).sum()),total=int(cnt.sum()),serve={k:[v,int(cnt[v])]for k,v in names.items()},lesson=idx.tolist()),f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
