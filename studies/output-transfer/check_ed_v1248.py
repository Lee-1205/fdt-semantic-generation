"""V1248. Backtracking Newton. Fit shared scores by conditional likelihood among the first 16 competitors, only within training partitions."""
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
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30+3*2**20 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==4 and plan['solve_cap']==48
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



def solve(H,y,guard):
    # 16-way conditional log likelihood on the covered training cases only.
    assert len(H)==len(y)and H.shape[1]==16
    H=H.astype('d')
    H-=H.mean(1,keepdims=True)
    std=np.sqrt(np.mean(H**2,axis=(0,1))).clip(.001)
    H/=std
    w=np.zeros(H.shape[2],'d');rho=.0005;index=np.arange(len(y))
    loss=[];steps=[];full=[]
    for j in range(12):
        guard()
        a=H@w
        a-=a.max(1,keepdims=True)
        p=np.exp(a)
        loss.append(float((np.log(p.sum(1))-a[index,y]).mean()+.5*rho*(w@w)))
        p/=p.sum(1,keepdims=True)
        u=np.einsum('ij,ijk->ik',p,H)
        G=(u-H[index,y]).mean(0)+rho*w
        Z=H.reshape(-1,len(w))
        V=(Z.T@(Z*p.reshape(-1,1))-u.T@u)/len(y)+np.eye(len(w))*rho
        step=np.linalg.solve(V,G)
        for e in range(12):
            guard()
            w1=w-(.5**e)*step
            a=H@w1
            a-=a.max(1,keepdims=True)
            obj=float((np.log(np.exp(a).sum(1))-a[index,y]).mean()+.5*rho*(w1@w1))
            if e==0:full.append(obj)
            if obj<=loss[-1]-.0001*(.5**e)*(G@step)+1e-13:break
        else:raise ValueError('no descent among 12 trial lengths')
        w=w1;steps.append(e)
    print('Newton',len(y),loss,steps,full,float(np.max(abs(G))),flush=True)
    assert max(np.diff(loss))<1e-8 and np.max(abs(G))<1.e-6
    return (w/std).astype('f'),dict(n=len(H),loss=loss,halves=steps,attempted=full,grad=float(np.max(abs(G))),train_acc=float(((H@w).argmax(1)==y).mean()))
def run():
    z=[];t=[]
    for idx in (1245,1246):
        A=load(idx,'scores')
        h=A['features'];y=A['win'];keep=y>=0
        z.append(h[keep]);t.append(y[keep])
    data={};audit={}
    for k,F,Y in [('joint',np.vstack(z),np.concatenate(t)),('stats',np.vstack(z)[:,:,:4],np.concatenate(t)),('novel',z[0],t[0]),('document',z[1],t[1])]:
        beta,info=solve(F,Y,guard);data[k]=np.pad(beta,(0,11-len(beta)))
        audit[k]=dict(**info,weights=data[k].tolist())
        assert np.isfinite(beta).all()
    save('model',**data)
    assert all(np.array_equal(load(1248,'model')[k],v)for k,v in data.items())
    record('fit',audit)
run()

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=4,solves=48,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
