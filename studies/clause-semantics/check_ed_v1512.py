"""V1512. Read both frozen packet variants without raw inputs. Perturb subject, polarity and detail."""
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
space=[]
def guard():
    watch.check()
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>105*2**30+5*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==280 and plan['solve_cap']==0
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



calls=0;solves=0
def tick(n=1,solve=0):
    global calls,solves
    guard();calls+=n;solves+=solve
    assert calls<=plan['max_calls'] and solves<=plan['solve_cap']
from graph_read_ed_v1495 import realize,Receiver
from detail_read_ed_v1508 import DetailReader
net=DetailReader(read,load);baseline=Receiver(read,load)
def render(d):
    # Run the frozen modifier decoder separately where needed.
    view=dict(d);view['modifier']=np.zeros_like(d['modifier'])
    new=net.decode(view,tick)
    if d['modifier'].any():
        keys=('core','extra','overflow','negative','recipient','qualifier','opener','temporal','trailing','modifier','sub','owner','repeat')
        desc=realize({k:d[k]for k in keys},baseline,tick)
        for x,y in zip(new,desc):
            if x['text']and None not in y['modifier']:
                x['text']=' '.join([x['text']]+[w for w in y['modifier']if w])
            else:x['text']=None
    return new
for name in ('source','contrast'):
    d=dict(load(1511,name))
    old=realize(dict(load(1511,name+'_old')),baseline,tick)
    out=dict(normal=render(d),old=old)
    for mode in ('erase','flip','polarity','context','pp','alternative','quoted'):
        z={k:v.copy()for k,v in d.items()}
        if mode=='erase':z['core'][:,3,:192]=0
        elif mode=='flip':z['core'][:,[0,3]]=d['core'][:,[3,0]]
        elif mode=='polarity':z['negative'][:,1,0]^=True
        elif mode=='context':
            for i,j in zip(*np.where(z[mode])):
                r,k=divmod(j,7)
                if k==3:z['core'][i,r,:192]=0
                else:z['extra'][i,r,int(k>3),k%4,:192]=0
        else:z[mode][:]=0
        out[mode]=[y['text']for y in render(z)]
    record(name,out)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
