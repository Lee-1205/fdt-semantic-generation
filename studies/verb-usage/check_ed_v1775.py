"""V1775. Aligned sparse windows for side-channel interventions on the full inventory"""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from memory_ed_v1637 import Watch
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
    sample=watch.check()
    assert sample['ram']>=8*2**30
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>82*2**30+512*2**20+15*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==48 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

A=Path('research/artifacts')
def loc(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(loc(i,n+'.json').read_bytes())
def load(i,n):return np.load(loc(i,n+'.npz'),allow_pickle=False)
def save(n,**kw):
    guard()
    assert sum(f.stat().st_size for f in root.rglob('*')if f.is_file())+sum(t.nbytes+2048 for t in kw.values())+2**18 < plan['output_mib']*2**20
    with (root/(n+'.npz')).open('xb')as f:np.savez_compressed(f,**kw)
def record(n,j):
    guard()
    assert sum(f.stat().st_size for f in root.rglob('*')if f.is_file())+len(json.dumps(j,allow_nan=False,indent=1).encode())+2**18 < plan['output_mib']*2**20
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
from windows_ed_v1775 import window
from web_ed_v1113 import encode
from morph_ed_v1094 import TARGET
def prepare():
    p=load(1528,'vectors')
    bank=dict(p=p['membership'],pw=p['weight'])
    g=read(1094,'grammar');idx={s:i for i,s in enumerate(read(1096,'roots'))}
    v=read(900,'keys')['vocab']
    q=dict(load(1096,'model'))
    tags=np.array([TARGET.index(k)+1 if k in TARGET else 0 for k in g['tags']])
    src=load(1757,'gloss')['site'];t=load(980,'train');o=t['o'];xx=t['x']
    rows=np.unique(np.searchsorted(o,src,side='right')-1)
    cols=[];vals=[]
    for j in range(0,len(rows),5000):
        tick()
        block=rows[j:j+5000];l=o[block];h=o[block+1]
        sentences=[[v[u]for u in xx[s:e]]for s,e in zip(l,h)]
        z=encode(sentences,g,q,idx,guard)
        z['mark']=tags[z['g']]
        sites=src[(src>=l[0])&(src<h[-1])]
        m=np.searchsorted(h,sites,side='right')
        assert (sites>=l[m]).all()
        a,b=window(z,z['o'],sites-l[m]+z['o'][m],bank,tick)
        cols.append(a);vals.append(b)
    assert sum(len(x)for x in cols)==59217
    save('gloss',idx=np.vstack(cols),wt=np.vstack(vals))
    for i,name,u,key in [(1354,'fit',1752,'scoring'),(1355,'dev',1762,'decision')]:
        z=dict(load(1100,name))
        sites=load(u,key)['sites'if name=='fit'else 'pos']
        a,b=window(z,load(i,'boundaries')['o'],sites,bank,tick)
        save(name,idx=a,wt=b)
prepare()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
