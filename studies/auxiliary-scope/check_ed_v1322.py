"""V1322. Paired web transformations on tokenized pronoun-adjacent forms before checking any annotation. Long, short, shifted tense or modal, inserted negative."""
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
    assert free>108*2**30+5*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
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
from auxiliary_ed_v1317 import flat
def scan(tokens):
    # Paired interventions on pronoun + finite form. No parse or reference here.
    for j in range(1,len(tokens)-1):
        subject=flat(tokens[j-1]);v=flat(tokens[j])
        if subject not in ('we','you','i','he','she','it','they'):continue
        if flat(tokens[j+1]) in ("n't",'nt','not','never','no','neither','nor'):continue
        shifts=[('will',"'ll",'would')]
        if subject in ('we','you','i','they'):
            shifts.append(('have',"'ve",'had'))
            shifts.append(('am',"'m",'was')if subject=='i'else ('are',"'re",'were'))
        for long,short,other in shifts:
            if v in (long,short):
                yield j,long,short,other
src=[];keys=[]
for name,p,k in [('dev',1093,'dev_words'),('transfer',1121,'words')]:
    raw=read(p,k);tick()
    for s,line in enumerate(raw):
        for j,x,y,z in scan(line):
            keys.append([name,s,j,x,y,z])
            for vals in ([x],[y],[z],[x,'not']):
                src.append(line[:j]+vals+line[j+1:])
assert 100<len(keys)<800 and len(src)==4*len(keys)
record('source',src);record('sites',keys)
record('report',dict(groups=len(keys),lines=len(src),words=sum(map(len,src)),longest=max(map(len,src))))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
