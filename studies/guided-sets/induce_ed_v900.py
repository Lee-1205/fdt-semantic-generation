"""V884. Audit all saved checkpoints and construct count baselines. No evaluation labels."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from ed_memory_v576 import Watch
w=Watch();w.check(True)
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
    w.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from collections import Counter,defaultdict
from data_ed_v779 import tokenizer
import re,zipfile
A=Path('research/artifacts/ed_v881_dec16')
S=Path('research/artifacts/ed_v898_dec17')
def read(f):return json.loads(f.read_bytes())
def save(k,x):
    with (root/k).open('x')as f:json.dump(x,f,separators=(',',':'))
for k in ('LICENSE','SemCor_README','origin.txt','semcor_origin.txt'):
    with (root/k).open('xb')as f:f.write((S/k).read_bytes())
wn=zipfile.ZipFile(S/'wordnet31.zip')
sc=zipfile.ZipFile(S/'semcor.zip')
assert wn.read('wordnet31/LICENSE')==(root/'LICENSE').read_bytes()and sc.read('semcor/README')==(root/'SemCor_README').read_bytes()
C='ACT ANIMAL ARTIFACT ATTRIBUTE BODY COGNITION COMMUNICATION EVENT FEELING FOOD GROUP LOCATION MOTIVE NATURALOBJECT OTHER PERSON PHENOMENON PLANT POSSESSION PROCESS QUANTITY RELATION SHAPE STATE SUBSTANCE TIME'.split()
V='body change cognition communication competition consumption contact creation emotion motion perception possession social stative'.split()
labels=['n.'+x for x in C]+['v.'+x for x in V]
def cl(num):
    if num==3:return 14
    if 4<=num<=17:return num-4
    if 18<=num<=42:return num-3
    return -1
def valid(x):return x.isascii()and x.isalpha()and len(x)>=2
def lines(name):
    for ln in wn.open('wordnet31/'+name):
        if not ln.startswith(b' '):yield ln.decode('latin1').split('|')[0].split()
# 40 general hubs, 984 fine subsets. Choose immediate hypernyms with many distinct spellings.
graph={};support=defaultdict(set);names={};ranked={};forms=defaultdict(set)
for pos in ('noun','verb'):
    for n,r in enumerate(lines('data.'+pos)):
        if n%5000==0:guard()
        key=(pos[0],r[0]);cat=cl(int(r[1]));j=4+2*int(r[3],16)
        names[key]=r[4]
        parents=[(r[i+2],r[i+1])for i in range(j+1,j+1+4*int(r[j]),4)if r[i]in ('@','@i')]
        if cat==-1:continue
        words=[x.lower()for x in r[4:j:2]if valid(x)]
        for h in parents:support[(cat,h)].update(words)
        graph[key]=(cat,parents)
    for r in lines('index.'+pos):
        if valid(r[0]):ranked[(r[0],pos[0])]=[(pos[0],u)for u in r[-int(r[2]):]]
    for r in lines(pos+'.exc'):
        if valid(r[0]):forms[r[0]].update((u,pos[0])for u in r[1:]if (u,pos[0])in ranked)
# Allocate a minimum number per represented class when available.
pool=sorted((k for k in support if len(support[k])>=3),key=lambda k:(-len(support[k]),k))
fine=[]
for i in range(40):fine.extend([k for k in pool if k[0]==i][:5])
F=set(fine)
fine+=[k for k in pool if k not in F][:984-len(fine)]
assert len(fine)==984
idx={k:i+40 for i,k in enumerate(fine)}
parent=list(range(40))+[a for a,b in fine]
titles=labels+[labels[a]+'/'+names[b]+'@'+''.join(b)for a,b in fine]
def anchor(h):
    if h not in graph:return None
    a,ps=graph[h]
    return min([idx[a,p] for p in ps if (a,p)in idx]or[a])
# Compile 3.1 offline prior. No gloss or sentence examples. Compiled spelling vocabulary excludes eval.
for w0,pos in sorted(ranked):
    forms[w0].add((w0,pos))
    if pos=='n':endings=[w0+'es' if w0.endswith(('s','x','ch','sh'))else w0+'s']
    else:endings=[w0+'s',w0+'ed',w0+'ing'] if not w0.endswith('e')else [w0+'s',w0+'d',w0[:-1]+'ing']
    if w0.endswith('y')and len(w0)>2 and w0[-2]not in 'aeiou':endings.append(w0[:-1]+'ies')
    for v in endings:
        if v and (v,pos)not in ranked and not any(e[1]==pos for e in forms.get(v,())):forms[v].add((w0,pos))
guard()
# Separate documents by deterministic hash. No annotation-dependent tokenization.
docnames=sorted(i for i in sc.namelist() if i.endswith('.xml')and '/tagfiles/'in i)
assert len(docnames)==352
def held(s):return int(hashlib.sha256(('899:'+s).encode()).hexdigest(),16)%5==0
def words(txt):return re.findall('[a-z]+|[0-9]+|[^a-z0-9\\s]',txt.lower().replace('_',' '))
def norm(t):return ' '.join(t)
train=[];test=[];discard=Counter()
for i,fn in enumerate(docnames):
    guard()
    data=sc.read(fn).decode('latin1')
    for si,s in enumerate(re.findall(r'<s\s[^>]+>(.*?)</s>',data,re.S)):
        ts=[];ys=[]
        for attr,x in re.findall(r'<(?:wf|punc)([^>]*)>([^<]*)</(?:wf|punc)>',s):
            bits=words(x);g=re.search(r'lexsn="([12]):(\d\d):[^"; ]*"',attr)
            if g and len(bits)==1 and valid(bits[0])and 'wnsn="0"'not in attr and cl(int(g[2]))>=0:
                ys.append([len(ts),cl(int(g[2]))])
            ts+=bits
        if not ys or len(ts)>100:discard['length_or_none']+=1;continue
        (test if held(fn) else train).append((ts,ys,i,si))
guard()
tok=tokenizer()
z=np.load('runs/ed_v882_dec16/features.npz')
off=z['offsets'];em=z['emitted']
assert len(off)==3342 and off[2006]==36838 and len(em)==61223
# Decode BPE emissions, without any given boundaries. Each BPE endpoint points to its final lexical unit.
web=[];ends=[]
for i in range(len(off)-1):
    chunks=[tok.decode_single_token_bytes(int(j))for j in em[off[i]:off[i+1]]]
    wr=[];link=[];prev=b''
    for b in chunks:
        units=words(b.decode('latin1'))
        if prev and units and prev[-1:].isalpha()and b[:1].isalpha()and wr:wr[-1]+=units.pop(0)
        wr+=units;link.append(max(0,len(wr)-1));prev=b
    web.append(wr or ['?']);ends.append(link)
fit=[[] for _ in range(2006)]
for i,j,c,l,d in read(A/'supervision.json'):fit[i].append([ends[i][j],c])
assert sum(map(len,fit))==7559
seen=set(norm(x)for x in web)
def uniq(rows):
    for t,y,i,j in rows:
        k=norm(t)
        if k not in seen:
            seen.add(k);yield (t,y,i,j)
        else:discard['duplicate']+=1
train=list(uniq(train));test=list(uniq(test))
assert not set(i for t,y,i,j in train)&set(i for t,y,i,j in test)
alltrain=train+[(t,y,-1,i)for i,(t,y)in enumerate(zip(web,fit))]
# Active vocabulary from training + *all* WordNet. Sparse spelling -> compact embedding index, never query an external dictionary at inference.
counts=Counter(x for t,y,i,j in alltrain for x in t)
vocab=['<pad>','<unk>']+sorted(set(counts)|set(forms))
word={x:i for i,x in enumerate(vocab)}
print(len(vocab),len(train),len(test),flush=True)
assert len(vocab)<300000
def seed_for(x):
    acc=Counter()
    for k in sorted(forms.get(x,())):
        for s in sorted(ranked[k]):
            h=anchor(s)
            if h is not None:acc[h]+=1/len(ranked[k])
    return acc
# Sparse list of coarse or fine positives. Graph is discarded by the model.
sid=np.zeros((len(vocab),12),np.int16);weights=np.zeros(sid.shape,np.float32)
for i,x in enumerate(vocab):
    if i%10000==0:guard()
    c=seed_for(x)
    for j,(k,v)in enumerate(sorted(c.items(),key=lambda a:(-a[1],a[0]))[:12]):sid[i,j]=k;weights[i,j]=v
weights/=weights.sum(1,keepdims=True).clip(1e-8)
assert len(set(sid[weights>0].tolist()))>=990
# Encode only words that appear. Fixed vocab remains separately reloadable.
allrows=alltrain+[(t,[],0,i)for i,t in enumerate(web[2006:])]+[(t,[],i,j)for t,y,i,j in test]
nt=len(alltrain);ne=len(allrows)-nt
flat=[word.get(x,1)for t,y,i,j in allrows for x in t]
ofs=np.cumsum([0]+[len(t)for t,y,i,j in allrows])
assert max(np.diff(ofs))<=160 and len(flat)<1200000
ytrain=np.full(ofs[nt],-1,np.int16)
for i,(t,ys,_,_) in enumerate(alltrain):
    for j,c in ys:ytrain[ofs[i]+j]=c
# Controls use identical order. Oversample local web train in each pass, fixed shuffled buckets.
order=[];rng=np.random.default_rng(899)
for ep in range(4):
    queue=list(range(len(train)))+list(range(len(train),nt))*4
    rng.shuffle(queue);queue.sort(key=lambda i:len(allrows[i][0])//8)
    rows=[queue[k:k+64] for k in range(0,len(queue),64)]
    rng.shuffle(rows);order.extend(rows)
nweb=len(web)-2006
save('train_order.json',order)
save('keys.json',dict(vocab=vocab,names=titles,classes=labels,documents=docnames))
save('scoring.json',dict(test=[[t,y,i,j]for t,y,i,j in test],web=ends[2006:]))
with (root/'split.npz').open('xb')as g:np.savez(g,ids=np.array(flat,np.int32),offsets=ofs,labels=ytrain,ix=sid,weight=weights,parent=np.array(parent,np.int16))
g=np.load(root/'split.npz')
assert np.array_equal(g['weight'],weights)and np.array_equal(g['ids'],flat)
m=dict(vocab=len(vocab),fit_sc=len(train),test_sc=len(test),fit_doc=len(set(t[2]for t in train)),test_doc=len(set(t[2]for t in test)),train=nt,test=ne,words=len(flat),web=nweb,labels=int((ytrain!=-1).sum()),train_sc_labels=sum(len(t[1])for t in train),test_sc_labels=sum(len(t[1])for t in test),seeded=int((weights[:,0]>0).sum()),steps=len(order),exposure=sum(map(len,order)),test_tokens=int(ofs[-1]-ofs[nt]),maxlen=int(max(np.diff(ofs))),omitted=discard)
save('meta.json',m)
guard()
assert all(sha(f)==v for f,v in plan['files'].items())
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,info=m)))
print('CPU_PREFLIGHT_PASS')
