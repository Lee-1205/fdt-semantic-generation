"""V1600. Generate a new English contrast panel before any encoding."""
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
    sample=watch.check()
    assert sample['peak_private']<1500*2**20 and sample['ram']>=10*2**30
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>82*2**30+512*2**20+1*2**20,('disk',free)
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
# Only generation and later scoring can read the explanation labels.
# None of the new words or spelling alternatives are encoded in the later reader.
nouns=[
('helen','ring',('sold','sell','sold','gold','band'),('heard','hear','heard','telephone','ringing')),
('edward','tie',('wore','wear','worn','silk','necktie'),('broke','break','broken','family','link association')),
('rachel','trunk',('opened','open','opened','car','boot'),('examined','examine','examined','human','body')),
('jack','line',('noticed','notice','noticed','deep','wrinkle'),('wrote','write','written','short','note')),
('susan','plot',('bought','buy','bought','garden','patch'),('discovered','discover','discovered','secret','game')),
('henry','ground',('tested','test','tested','dry','soil earth'),('questioned','question','questioned','legal','reason')),
('grace','floor',('washed','wash','washed','wooden','flooring'),('reached','reach','reached','upper','story')),
('ben','stock',('tasted','taste','tasted','chicken','broth'),('checked','check','checked','store','inventory store')),
('clara','picture',('watched','watch','watched','motion','film'),('sold','sell','sold','oil','painting')),
('louis','interest',('sold','sell','sold','financial','stake'),('described','describe','described','personal','pastime')),
('kate','step',('repaired','repair','repaired','stone','stair'),('proposed','propose','proposed','safety','measure')),
('frank','view',('enjoyed','enjoy','enjoyed','sea','scene sight'),('defended','defend','defended','political','opinion perspective'))]
people=[
('helen','edward','warned','warn'),('clara','louis','helped','help'),
('harry','susan','visited','visit'),('grace','frank','questioned','question'),
('henry','kate','followed','follow'),('david','anna','invited','invite'),
('richard','ben','attacked','attack'),('jack','rachel','thanked','thank')]
def clause(actor,patient,past,verb,part,pas,neg,plural,date):
    if pas:
        out=patient+['were' if plural else 'was']+(['not'] if neg else [])+[part,'by',actor]
    else:
        out=[actor]+(['did','not',verb] if neg else [past])+patient
    return out+[date]
data=[]
for k,(actor,noun,u,v) in enumerate(nouns):
    for sense,(past,verb,part,mod,alts)in enumerate([u,v]):
        # Full count by date crossing. Include two counts for the same event.
        for axis in (range(6) if k in [0,1,2,3,4,8,10,11] else range(2)):
            qty=('', 'two', 'three')[axis//2]
            plural=bool(qty)
            obj=['the']+([qty]if qty else [])+[mod,noun+('s'if plural else '')]
            date='today' if axis%2 else 'yesterday'
            for pas in [0,1]:
                for neg in [0,1]:
                    s=clause(actor,obj,past,verb,part,pas,neg,plural,date)
                    data.append((s,['noun',k,sense,axis,pas,neg,actor,verb,noun,mod,qty,date,alts.split()]))
for k,(a,b,past,verb)in enumerate(people):
    for sense,(actor,noun)in enumerate([(a,b),(b,a)]):
        for axis in [0,1]:
            date='today' if axis else 'yesterday'
            for pas in [0,1]:
                for neg in [0,1]:
                    s=clause(actor,[noun],past,verb,past,pas,neg,False,date)
                    data.append((s,['people',k,sense,axis,pas,neg,actor,verb,noun,'','',date,[]]))
# Controls for unsupported scope, tense and ambiguous coordinates.
for k,(a,b,past,verb)in enumerate(people):
    for j,text in enumerate([f'{a} never {past} {b} yesterday',f'{a} did not always {verb} {b} yesterday',
          f'{a} might not {verb} {b} today',f'{a} said {b} did not {verb} {a} yesterday',
          f'{a} and {b} {past} paul yesterday',f'{a} did not {verb} {b} or paul yesterday']):
        data.append((text.split(),['scope',k,j]))
old={tuple(v)for v in read(1572,'source')}
assert len(data)==624 and len(set(tuple(s)for s,t in data)-old)==len(data)
assert len({tuple(t[:6]) for s,t in data if t[0]!='scope'})==576
order=np.random.default_rng(1600).permutation(len(data));tick()
record('source',[data[i][0]for i in order]);record('labels',[data[i][1]for i in order])
record('plan',dict(nouns=448,people=128,scope=48,seed=1600,
    contrast='For eight countable heads, cross singular, two, three with yesterday and today, voice, polarity and sense. Report all simulated lexical targets separately from event fidelity. Do not credit lexical substitutions as general sentence equivalence.',
    scope_note='Unsupported structure control. Count unsafe emissions separately.',
    basis='Paired negation, voice, same-name reversal, noun meaning and number/time. New human-readable compositions of known words. Candidate alternatives checked against training inventory before encoding. Some loose associations are diagnostic only. Include all misses.',
    measures='First reproduce 80 prior sentences and test shift after alignment. Score all new forms, lexical alternatives, negation and voice flips, entity swap, time/amount removal. Isolate available senses vs full. Phrase and polarity boundaries.'))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
