"""V1276. Frozen decoder factorial. Anonymous role exchange, modifier transfer, no labels."""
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
    assert free>108*2**30+20*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==40 and plan['solve_cap']==0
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
from operators_ed_v1220 import decode
from lexeme_ed_v1224 import project_weak,realize,exchange
from phrase_ed_v1268 import readout
from change_ed_v1263 import Change
change=Change(load)
stats={}
for name in ["names","verbs","joint","dev","transfer"]:
    z=dict(load(1275,name+'_trusted_packet'));q=dict(load(1275,name+'_trusted_scene'))
    tick(2);b=dict(decode(z,load,read,guard));words,info=project_weak(z,load,read,guard)
    normal=realize(z,b['relation'],words)
    switched=realize(z,b['exchange'],exchange(z['offset'][:-1],words))
    tick(2);out=readout(z,q,load,read,guard)
    def output(core,phrase):
        return None if core is None or phrase['values'] and not phrase['text'] else ' '.join([core]+([phrase['text']]if phrase['values']else []))
    # Transfer the entire modifier packet without changing the core, independent of labels.
    take=np.roll(np.arange(len(out)),1)
    intervention={k:(v[take]if k not in ('X','missing')else v)for k,v in q.items()}
    tick(2);transferred=readout(z,intervention,load,read,guard)
    assert transferred==[out[j]for j in take]
    full=[output(x,y)for x,y in zip(normal['out'],out,strict=True)]
    strict=[s if y['strict']else x for s,x,y in zip(full,normal['out'],out,strict=True)]
    swap=[output(x,y)for x,y in zip(normal['out'],transferred,strict=True)]
    record(name,dict(normal=normal,switched=switched,adj=out,full=full,strict=strict,swap=swap))
    tick(2);S=change.scores(q['X'],q['missing'],guard)
    prior,C=change.packet(q['X'])
    assert all(np.isfinite(v).all() for v in S.values())
    save(name+'_sense',**{k:v.argmax(1).astype('i2') for k,v in S.items()},norm=np.linalg.norm(C,axis=1),prior=prior)
    stats[name]=dict(rows=len(out),attached=sum(bool(v['values'])for v in out),read=sum(bool(v['text'])for v in out),nulls=full.count(None))
record('report',stats)


assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
