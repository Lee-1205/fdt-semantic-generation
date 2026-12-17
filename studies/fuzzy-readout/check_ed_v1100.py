"""V1100. Integrate lemma, form, reusable prior and sentence context. Four bounded CPU stream passes including checks, no labels or neural update."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==4 and plan['solve_cap']==0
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

from combine_ed_v1097 import packet,compose
from morph_ed_v1094 import Analyzer,TARGET
g=read(1094,'grammar');an=Analyzer(g)
names=read(1096,'roots');index={w:i for i,w in enumerate(names)}
q=dict(load(1096,'model'));v=read(900,'keys')['vocab'];u=load(900,'split')
ids=u['ids'];offsets=u['offsets']
assert q['soft'].shape==(14097,1024)
def encode(x,o):
    fam=np.empty(len(x),'i');t=np.zeros(len(x),'i1')
    for j,(l,r) in enumerate(zip(o,o[1:])):
        if not j%128:guard()
        sent=[v[w]for w in x[l:r]]
        for i,(lemma,tag) in enumerate(an.parse(sent),int(l)):
            fam[i]=index.get(lemma,-1)
            if tag in TARGET:t[i]=1+TARGET.index(tag)
    ctx=packet(q,fam,o,guard)
    out=dict(mark=t)
    # Only component addresses and magnitudes are exported. Keep Kc independent of Kp.
    for key in ('p','c'):
        out[key]=np.empty((len(x),24),'i2')
        out[key+'w']=np.empty((len(x),24),'f2')
    for i in range(0,len(x),1024):
        guard()
        k=slice(i,i+1024)
        prior,cue,_=compose(q,fam[k],ctx[k])
        for key,a in [('p',prior),('c',cue)]:
            idx=np.argpartition(-a,23,axis=1)[:,:24]
            # Canonicalize by address, not weight; mask zero mass padding.
            idx.sort(axis=1)
            val=np.take_along_axis(a,idx,axis=1)
            out[key][k]=np.where(val>0,idx,0)
            out[key+'w'][k]=val
    return out,fam
stats={}
for part,b,e in [('fit',0,28888),('dev',32229,38838)]:
    o=offsets[b:e+1]-offsets[b];x=ids[offsets[b]:offsets[e]]
    assert len(x)==(677149 if b==0 else 153559)
    r,fam=encode(x,o)
    check,j=encode(x[:o[30]],o[:31])
    assert np.array_equal(j,fam[:len(j)]) and all(np.array_equal(check[k],r[k][:len(j)])for k in r)
    for key in ['pw','cw']:assert np.isfinite(r[key]).all()
    stats[part]=dict(n=len(x),known=int((fam>=0).sum()),known_context=int((r['cw'].max(1)>0).sum()),changed=int((fam!=q['address'][x]).sum()),unk=int((x==1).sum()))
    # Audit sidecar is never supplied to the reader. No lexical fallback.
    save(part,**r)
    save(part+'_audit',family=fam,static=q['address'][x],surface=x)
    del r
record('streams',stats)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=4,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
