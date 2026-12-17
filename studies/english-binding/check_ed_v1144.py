"""V1144. Isolate training dependency targets, finite document order and preexisting distance errors. No inference or tuning."""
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

import re,collections
from pathlib import Path
seq=0;at=0;arcs=[];rel=[];pos=[];hits=[]
w=read(1093,'train_words');docs=read(1093,'train_docs')
path=A/'ed_ewt_r217_dec15/en_ewt-ud-train.conllu'
assert sha(path)=='6fe5692f2e02198262483daba0626efe346dd19f0ce6c3ee7728b08af9b90a9c'
for block in path.read_text(encoding='utf8').split('\n\n'):
    if not block.strip() or seq==len(w):continue
    doc=re.search('^# sent_id = (.+)$',block,re.M)[1].rsplit('-',1)[0]
    rows=[e.split('\t') for e in block.splitlines() if e.split('\t')[0].isdigit()]
    if doc!=docs[seq] or [r[1]for r in rows]!=w[seq]:continue
    if seq%64==0:guard()
    assert [int(r[0])for r in rows]==list(range(1,len(rows)+1))
    assert sum(r[6]=='0'for r in rows)==1
    for i,r in enumerate(rows):
        h=int(r[6])-1
        assert h!=i and -1<=h<len(rows)
        arcs.append(h);rel.append(r[7]);pos.append(r[3])
        if r[3]!='VERB':continue
        a=[j for j,t in enumerate(rows)if t[6]==r[0]and t[7]=='nsubj']
        b=[j for j,t in enumerate(rows)if t[6]==r[0]and t[7]=='obj']
        if len(a)==len(b)==1:hits.append([seq,at+a[0],at+i,at+b[0]])
    at+=len(rows);seq+=1
assert at==177184 and seq==10281
H=np.array(hits,'i');assert np.array_equal(H,load(1114,'train')['hits'])
assert len(H)==4676 and len(np.unique(H[:,2]))==len(H)
names=sorted(set(rel));classes=sorted(set(pos))
def ids(a,b):return np.array([b.index(k) for k in a],'i')
o=load(1113,'train')['o']
assert np.array_equal(np.diff(o),list(map(len,w)))
R=np.full((at,2),-1,'i');R[H[:,2]]=H[:,[1,3]]-o[H[:,0],None]
target=np.column_stack([R,np.asarray(arcs,'i'),ids(rel,names),ids(pos,classes)])
assert target.shape==(177184,5)
save('train',target=target)
record('classes',dict(rel=names,pos=classes))
# Reproducible length-bucketed batches. Each sentence once per epoch.
rng=np.random.default_rng(1146)
order=[]
for _ in range(12):
    key=np.diff(o)+rng.random(len(w))*5
    ix=key.argsort()
    packs=[ix[j:j+64]for j in range(0,len(w),64)]
    # Keep final short batch last. Shuffle within each pack as well as pack order.
    p=[packs[j]for j in rng.permutation(len(packs)-1)]+[packs[-1]]
    row=np.concatenate([rng.permutation(b)for b in p])
    assert np.array_equal(np.sort(row),np.arange(len(w)))
    order.append(row)
order=np.asarray(order,'i');save('order',order=order)
assert order.shape==(12,10281)
report={}
for name in ('dev','transfer'):
    h=load(1124,name)['h'];a=load(1129,name+'_role')['combined']
    z=dict(load(1113,'dev')if name=='dev'else load(1121,'held'))
    tags=read(1094,'grammar')['tags'];verb=np.array([t.startswith('VB')for t in tags])[z['g']]
    oo=z['o'];nv=np.add.reduceat(verb.astype(int),oo[:-1])[h[:,0]]
    sizes=np.diff(oo)[h[:,0]]
    gap=np.max(np.abs(h[:,2:3]-h[:,[1,3]]),axis=1)
    multi=np.bincount(h[:,0])[h[:,0]]>1
    records={int(t[2]):t for t in a}
    p=np.array([records.get(int(k),[-1]*4)for k in h[:,2]])
    det=p[:,0]>=0;ok=(p==h).all(1)
    out={}
    for key,m in [('all',gap>0),('near',gap<=3),('far',gap>3),('multiple',multi),('one_pred',nv<=1),('several_pred',nv>1),('long',sizes>32),('two_long',multi&(sizes>32))]:
        out[key]=[int(k[m].sum()) for k in [gap>0,~det,det&~ok,det&(p[:,1]!=h[:,1]),det&(p[:,3]!=h[:,3]),ok]]
    report[name]=out
assert report['dev']['all'][-1]+report['transfer']['all'][-1]==715
record('baseline',report)


guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
