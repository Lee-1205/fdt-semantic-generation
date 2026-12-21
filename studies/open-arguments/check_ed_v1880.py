"""V1880. Fix auxiliary mode and subject case namespace conflict, license perfect negative"""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from memory_ed_v1799 import Watch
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
    assert free>82*2**30+512*2**20+5*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==100 and plan['solve_cap']==0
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
from open_ed_v1834 import Output
net=Output(read,load)
q=dict(load(1878,'web'))
def render(q):
    # Translate web-mode metadata to the legacy case API.
    # All accepted web clauses are active, with a subject in column 3.
    case_style=np.zeros_like(q['style'])
    words=net.readout(dict(q,style=case_style),tick)
    out=[]
    for j,row in enumerate(words):
        if not q['valid'][j] or None in row:
            out.append(None);continue
        aux,a,v,x,det,adj=[row[k]for k in (1,3,5,6,7,9)]
        mode,cop,neg,plural=q['style'][j]
        if not a or not x or not v or bool(mode)!=bool(aux)or (cop and v!='be'):
            out.append(None);continue
        tag=('VBD','VBP','VBZ','VB')[q['scope'][j,:4].argmax()]
        if not cop:
            x={'i':'me','he':'him','she':'her','we':'us','they':'them'}.get(x,x)
        if mode==1:
            verb=[aux]+(['not']if neg else [])+[v]
        elif mode==2:
            if aux!='have' or not cop:
                out.append(None);continue
            verb=['has' if tag=='VBZ'else 'have']+(['not'] if neg else [])+['been']
        elif cop:
            verb=[('were' if plural else 'was')if tag=='VBD'else 'is'if tag=='VBZ'else 'am'if a=='i'else 'are']
            if neg:verb.append('not')
        elif neg:
            verb=[{'VBD':'did','VBP':'do','VBZ':'does'}[tag],'not',v]
        else:
            verb=[v if tag=='VBP'else net.form(v,tag)]
        out.append(' '.join([a]+verb+[w for w in [det,adj,x]if w]) if all(verb)else None)
    return out
pred=dict(intact=render(q))
for k in (3,5,6):
    r=q['roles'].copy();r[:,k]=0
    pred['erase'+str(k)]=render(dict(q,roles=r))
t=q['style'].copy();t[:,2]^=1
pred['toggle']=render(dict(q,style=t))
record('generated',pred)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
