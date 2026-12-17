"""V1244. Construct two TRAIN cross-fitting plans for reader calibration, one by document and one by fuzzy prior identity."""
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
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30+2*2**20 and not (root/'cpu_preflight_owned/STOP').exists()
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



import re,zipfile
def assignment():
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

    ix=load(1101,'targets')['at']
    locs=np.array([q[0] for q in rows])
    used=np.searchsorted(locs,ix)
    assert np.array_equal(locs[used],ix)
    docs=np.array([rows[i][1] for i in used])
    unique,inv=np.unique(docs,return_inverse=True)
    assert len(unique)==286
    group=np.random.default_rng(1244).permutation(len(unique))%4
    doc=group[inv].reshape(-1)
    X=load(1107,'fit')['X']
    u,ix=np.unique(X[:,9:201],axis=0,return_inverse=True)
    seq=np.random.default_rng(1242).permutation(len(u))%4
    family=seq[ix].reshape(-1)
    assert len(seq)==3558
    T=load(1230,'pairs')['train']
    cases=[]
    for k in range(4):
        for col in [family,doc]:
            valid=col==k
            trip=(~valid[T]).all(1)
            cases.append([int(valid.sum()),int(trip.sum())])
    save('folds',doc=doc.astype('i1'),family=family.astype('i1'))
    record('split',dict(documents=len(unique),collisions=overlaps,counts=cases))
assignment()

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
