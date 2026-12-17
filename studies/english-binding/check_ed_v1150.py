"""V1150. Fit modifier order from TRAIN relations only. Learn alias when nonalphabetic input has at least ten examples and a unique represented root. Reverse-order check."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==2 and plan['solve_cap']==0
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

from packet_ed_v1150 import packets,types,fit_order
from collections import Counter,defaultdict
w=read(1093,'train_words');tags=read(1093,'train_tags')
z=dict(load(1113,'train'));t=load(1144,'train')['target']
classes=read(1144,'classes')['rel']
h=load(1114,'train')['hits']
ofs,k,pos=packets(h,z['o'],t[:,2],t[:,3],classes)
nt=len(types(classes));a,nfit=fit_order(ofs,k,pos,nt)
rev=np.arange(len(h))[::-1]
u,v,p0=packets(h[rev],z['o'],t[:,2],t[:,3],classes)
b,n2=fit_order(u,v,p0,nt)
assert np.array_equal(a,b) and nfit==n2 and nfit>3500
bank=set(read(1096,'roots'))
stats=defaultdict(Counter);j=0
for sent,labels in zip(w,tags,strict=True):
    if j%1024<30:guard()
    for u,(r,_) in zip(sent,labels,strict=True):
        if not u.isalpha() and r.isalpha() and r in bank and not z['pw'][j].any():stats[u.lower(),int(z['g'][j])][r]+=1
        j+=1
assert j==177184
# Never resolve a surface form with competing annotated roots.
aliases=[[u,g,next(iter(c)),sum(c.values())]for (u,g),c in sorted(stats.items())if len(c)==1 and sum(c.values())>=10]
record('aliases',aliases)
save('layout',above=a)
record('summary',dict(records=len(h),ordinary=nfit,types=nt,components=len(pos),aliases=len(aliases),examples=sum(v[-1]for v in aliases)))

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=2,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
