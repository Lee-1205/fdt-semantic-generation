"""V1635. Numeric output. Allow a corroborated irregular paradigm only for previously missing tags."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from memory_ed_v1605 import Watch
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
    assert sample['peak_private']<1500*2**20 and sample['ram']>=8*2**30
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>82*2**30+512*2**20+3*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==112 and plan['solve_cap']==0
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

from analogy_ed_v1635 import Output
net=Output(read,load)
def run(scope):
    x=dict(load(1634,scope))
    choices=x.pop('alternatives')
    assert choices.shape==(len(x['valid']),4,192)
    res={}
    for mode in ('original','frequency','local','aligned','core','negated','voice','swap','time_intervene',
                 'drop_patient','drop_verb','drop_agent','drop_quantity','drop_date','aligned_negated'):
        p={k:v.copy()for k,v in x.items()}
        if mode in ('frequency','local','aligned','core','aligned_negated'):
            col={'frequency':0,'local':1,'core':3,'aligned':2,'aligned_negated':2}[mode]
            p['roles'][:,6]=choices[:,col]
        if mode in ('negated','aligned_negated'):p['style'][:,2]^=1
        if mode=='voice':p['style'][:,1]^=2
        if mode in ('time_intervene','number_intervene'):
            # Permute two numeric codes without any word/label lookup. The bank consists
            # exclusively of the two distinct observed non-null time or amount vectors.
            col=p['roles'][:,8] if mode=='time_intervene' else p['number']
            valid=p['valid'] & col.any(1)
            unique,inv=np.unique(col[valid],axis=0,return_inverse=True)
            assert len(unique)==2
            col[valid]=unique[1-inv.ravel()]
            p['valid'] &= valid
        if mode=='swap':p['roles'][:,[3,6]]=p['roles'][:,[6,3]]
        if mode in ('drop_patient','drop_verb','drop_agent','drop_date'):
            p['roles'][:,dict(drop_patient=6,drop_verb=5,drop_agent=3,drop_date=8)[mode]]=0
        if mode=='drop_quantity':p['number'][:]=0
        if mode=='swap':
            # A person-to-person exchange is meaningful only without noun phrase modifiers.
            p['valid'] &= ~p['scope'][:,1] & ~p['scope'][:,2] & ~p['required'][:,0]
        values,words=net.render(p,tick)
        if mode in ('original','frequency','local','aligned','core'):
            record(scope+'_'+mode+'_terms',words.tolist())
        res[mode]=values
    for name in ('drop_patient','drop_verb','drop_agent'):assert not any(res[name])
    for j,required in enumerate(x['required']):
        for k,mode in enumerate(('drop_quantity','drop_date')):
            if required[k]:assert res[mode][j] is None
            else:assert res[mode][j]==res['original'][j]
    record(scope+'_output',res)
run('new')

tick()
pairs=known=ok=0
for stem,exceptions in list(net.exceptions.items()):
    tags=net.analogy(stem)
    if not tags:continue
    assert set(tags.values())==set(exceptions) and len(tags)==2
    pairs+=1
    for tag,word in tags.items():
        evidence=net.rules.get((stem,tag),[])
        if len(evidence)==1:
            known+=1;ok+=int(evidence[0][1]==word)
record('analogy',dict(licensed=pairs,unique_training_labels=known,agreement=ok))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
