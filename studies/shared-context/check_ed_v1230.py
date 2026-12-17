"""V1230. Train-only different-document contrasts with the same spelling, lemma, coarse category, true POS and predicted grammar. Frozen output support."""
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



def experiment():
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
    
    
    keep=load(1101,'targets')['at']
    y=load(1101,'targets')['y']
    z=dict(load(1100,'fit'));fam=load(1100,'fit_audit')['family'][keep]
    assert len(keep)==48797 and len(np.unique(keep))==len(keep)
    assert np.array_equal(keep,np.sort(keep))
    where={x[0]:i for i,x in enumerate(rows)}
    valid=set(allowed);refs=read(942,'translation')
    out=read(1101,'vocab');terms=read(1101,'score_only')
    items=[rows[where[k]] for k in keep]
    groups=defaultdict(list)
    for j,(site,doc,_,w,c,lemma,sn,pos)in enumerate(items):
        assert where[site]in valid and not held(d['documents'][doc])
        assert terms[refs[lemma+'%'+sn][0]]==out[y[j]]
        groups[w,c,lemma,pos,fam[j],z['mark'][site]].append(j)
    def sample(seed,shuffle):
        rng=np.random.default_rng(seed);triples=[];ws=[]
        for key,ix in sorted(groups.items()):
            if len(ix)<3:continue
            senses=np.asarray([items[i][6] for i in ix])
            docs=np.asarray([items[i][1]for i in ix])
            if len(set(senses))<2 or len(set(docs))<3:continue
            if shuffle:senses=rng.permutation(senses)
            for j,i in enumerate(ix):
                if j%512==0:guard()
                ok=docs!=docs[j]
                good=np.flatnonzero(ok&(senses==senses[j]))
                bad=np.flatnonzero(ok&(senses!=senses[j]))
                if not len(good)or not len(bad):continue
                rng.shuffle(good);rng.shuffle(bad)
                for l in good[:4]:
                    neg=bad[docs[bad]!=docs[l]][:3]
                    for k in neg:
                        triples.append((i,ix[l],ix[k]));ws.append(key[0])
        a=np.asarray(triples,'i')
        u,inv,cnt=np.unique(ws,return_inverse=True,return_counts=True)
        wt=1./np.sqrt(cnt[inv].reshape(-1))
        wt/=wt.mean()
        for k in ('p','pw','mark'):
            v=z[k][keep];assert np.array_equal(v[a[:,0]],v[a[:,1]])and np.array_equal(v[a[:,0]],v[a[:,2]])
        return a,wt,dict(words=len(u),triples=len(a),centers=len(np.unique(a[:,0])),docs=len(set(items[j][1]for j in a.ravel())))
    tri,w,report=sample(1230,False);random_t,random_w,alt=sample(1230,True)
    # Save integer indices into the 48,797 TRAIN roles only, no held word or label tables.
    assert np.array_equal(keep,load(1101,'targets')['at'])
    save('pairs',train=tri,weight=w,shuffle=random_t,alt=random_w)
    record('audit',dict(real=report,shuffle=alt,labels=len(out),targets=len(keep),documents=len(set(i[1]for i in items))))
experiment()

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
