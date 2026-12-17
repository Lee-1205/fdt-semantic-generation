"""V1225. Equal-sized reference banks and identity projection control. Same subset, frozen maps."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==15 and plan['solve_cap']==0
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

from components_ed_v1096 import unit
from residual_ed_v1165 import project
def experiment():
    v=read(900,'keys')['vocab'];roots=read(1096,'roots');train=set(read(1114,'vocab'))
    with load(1096,'model')as f:W=f['lex'];D=f['D'];fit=f['train']
    with load(1163,'projection')as f:words=[v[i]for i in f['word']];old=f['W'];train0=f['train']
    idx={w:i for i,w in enumerate(words)}
    ix=np.array([idx.get(u,-1)for u in roots])
    known=np.array([w in train for w in roots])
    tr=known&fit&(ix>=0)
    assert np.array_equal(tr,train0) and tr.sum()==5221
    c=load(1165,'codes');P=project(c['address'],c['mass'],D,guard)
    R=load(1222,'map')['R']
    legacy=load(1165,'maps')['residual24']
    keep=np.flatnonzero(ix>=0)
    assert len(keep)==13336 and len(set(ix[keep]))==len(keep)
    assert np.allclose(np.linalg.norm(W[keep],axis=1),1,atol=1e-4)
    targets=np.flatnonzero(~tr[keep])
    ids=keep[targets]
    report={}
    for q,Q in [('surface',P[ids]@legacy),('family',P[ids]@R),('first_half',P[ids,:96])]:
        for label,B in [('surface',old[ix[keep]]),('family',W[keep])]:
            z=[]
            for j in range(0,len(Q),192):
                guard()
                z.extend((unit(Q[j:j+192])@B.T).argmax(1).tolist())
            good=np.asarray(z)==targets
            report[q+'_'+label]=dict(held=int(good[~known[ids]].sum()),calibration=int(good[known[ids]].sum()))
    record('report',dict(scores=report,candidates=len(keep),held=int((~known[ids]).sum()),calibration=int(known[ids].sum())))
experiment()

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=9,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
