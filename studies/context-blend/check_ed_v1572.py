"""V1572. Seal ordinary English object sense contrast and polarity diagnostic."""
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
    assert free>105*2**30+1*2**20,('disk',free)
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
# An authored probe of object senses in context. Targets fixed before extraction.
from morph_ed_v1094 import propose
pairs=[["mary read the funny story yesterday","tale","mary reached the top story yesterday","floor"],["peter paid the dinner bill","account","peter examined the bird bill","beak"],["jane heard the high note","tone","jane spent the dollar note","bill"],["paul removed the orange skin","peel","paul sold the animal skin","hide"],["james paid the import duty yesterday","tariff","james accepted the moral duty yesterday","responsibility"],["alice checked the delivery address","destination","alice delivered the public address","speech"],["george completed the history course","class","george followed the river course","path line"],["ann crossed the open field","plain","ann studied the scientific field","area study"],["tom joined the chess club","society","tom entered the dance club","nightclub"],["lucy enjoyed the early spring","springtime","lucy found the mountain spring","fountain"],["john wrote the scientific paper","composition","john bought the morning paper","newspaper"],["robert received the final mark","score","robert removed the dirty mark","stain"],["jane changed the awkward position","posture","jane accepted the management position","post"],["he noticed the sad face","expression","he painted the outer face","side"],["they built the local plant","works","they studied the native plant","flora"],["she remembered the correct answer","solution","she received the official answer","reply"],["george started the election drive","campaign","george cleaned the private drive","driveway"],["mary watched the film shot","scene","mary needed the flu shot","injection"],["paul won the national title","championship","paul lost the property title","deed"],["tom entered the inner court","courtyard","tom entered the criminal court","courtroom"]]
g=read(1094,'grammar')
samples=[];truth=[];tick()
for j,(a,b,c,d) in enumerate(pairs):
    assert not set(b.split()).intersection(d.split())
    for side,(s,other) in enumerate([(a,b),(c,d)]):
        for neg in [0,1]:
            row=s.split()
            if neg:row[1:2]=['did','not',propose(row[1],'VBD',g)]
            samples.append(row);truth.append([j,side,neg,row.index('the')+2,other.split()])
idx=np.random.default_rng(1572).permutation(len(samples))
assert len(set(tuple(row)for row in samples))==len(idx)==80
record('source',[samples[i]for i in idx]);record('labels',[truth[i]for i in idx])
record('contract',dict(scope='English transitive past, object plus one modifier. Evaluation words selected after checking training support. Only intended lexical senses, not interchangeability of synonyms.',primary='both intended nouns in paired contexts. Count missing as wrong. Same noun, mixed context, counterfactual exchange and fixed polarity controls.',natural='Use complete historical development stream, gold only in later independent review. Report coverage of senses with alternate attestations separately. No transfer of authored pairs into fitting.'))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
