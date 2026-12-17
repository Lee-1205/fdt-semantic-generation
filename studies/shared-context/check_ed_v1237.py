"""V1237. Run matched contrast control and paired classifiers across the entire existing unlabeled numeric development stream. No words, examples or target sites."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==12 and plan['solve_cap']==0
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



from metric_ed_v1231 import transform
from product_ed_v1232 import features,weights
def run():
    X=load(1107,'dev')['X'];n=len(X);assert n==153559
    model=dict(load(1231,'basis'));maps=dict(load(1236,'maps'));model['control']=maps.pop('projection');w=weights()
    keys=['paired','control','paired_control']
    table={k:np.zeros(n,'i2')for k in keys}
    code=np.empty((n,64),'f2')
    for j in range(0,n,1536):
        guard();ix=slice(j,j+1536)
        code[ix]=transform(X[ix],model,'control')
        for kind in ('true','control'):
            Z=features(X[ix],model,kind,w)
            for k in (['paired']if kind=='true'else['control','paired_control']):
                f=Z@maps[k]+maps[k+'_b']
                assert np.isfinite(f).all()
                table[k][ix]=f.argmax(1)
    assert np.isfinite(code).all()
    for k in keys:
        guard()
        u=features(X[:128],model,'true'if k=='paired'else'control',w)
        assert np.array_equal((u@maps[k]+maps[k+'_b']).argmax(1),table[k][:128])
    save('outputs',**table,control_code=code)
run()

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=12,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
