"""V1645. Paired histories with identical ambiguous clauses and common distractors at distances 1, 4, 17, 64 and 65."""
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
    assert free>82*2**30+512*2**20+4*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==5 and plan['solve_cap']==0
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

from morph_ed_v1094 import propose
items=[
 [
  "story",
  "mary described the last story",
  "children gathered to hear a fairy adventure about a magic castle",
  "tale",
  "the elevator rose past several apartments in the tall building",
  "floor"
 ],
 [
  "bill",
  "peter examined the large bill",
  "the waiter charged extra for wine and dessert after dinner",
  "account",
  "the bird caught a small fish between its jaws",
  "beak"
 ],
 [
  "note",
  "jane noticed the last note",
  "the piano player raised the pitch of the final chord",
  "tone",
  "the bank clerk counted the money and returned some change",
  "bill"
 ],
 [
  "skin",
  "paul removed the thick skin",
  "the fresh orange had a bitter outside and sweet juice",
  "peel",
  "the hunter prepared the dead animal for leather production",
  "hide"
 ],
 [
  "duty",
  "james discussed the new duty",
  "the government collected taxes on foreign goods at the border",
  "tariff",
  "the nurse promised to care for the injured child every day",
  "responsibility"
 ],
 [
  "address",
  "alice remembered the long address",
  "the mail carrier needed a street number to deliver the package",
  "destination",
  "the president spoke to a crowd during the national ceremony",
  "speech"
 ],
 [
  "course",
  "george described the entire course",
  "students attended lectures and took a final exam at college",
  "class",
  "the river turned south before it reached the sea",
  "path line"
 ],
 [
  "field",
  "ann described the new field",
  "cows ate grass in a meadow beside the farm",
  "plain",
  "a professor examined recent advances in medical research",
  "area study"
 ],
 [
  "club",
  "tom visited the new club",
  "members elected a committee to organize the next chess tournament",
  "society",
  "the dancers moved to loud music until the bar closed",
  "nightclub"
 ],
 [
  "spring",
  "lucy remembered the beautiful spring",
  "winter ended and flowers began to bloom in the warm air",
  "springtime",
  "clear water came from the rocks high in the mountains",
  "fountain"
 ],
 [
  "paper",
  "john read the long paper",
  "the scientist submitted original research to an academic journal",
  "composition",
  "the editor reported city news in the morning edition",
  "newspaper"
 ],
 [
  "mark",
  "robert noticed the final mark",
  "the teacher graded every exam and ranked the students",
  "score",
  "a drop of dark ink fell on the clean white shirt",
  "stain"
 ],
 [
  "position",
  "jane changed the current position",
  "the patient bent her knees while sitting in the chair",
  "posture",
  "the company hired a new manager and offered a larger salary",
  "post"
 ],
 [
  "face",
  "he studied the familiar face",
  "the child began to smile when she heard the joke",
  "expression",
  "the stone wall had a flat surface facing the garden",
  "side"
 ],
 [
  "plant",
  "they described the new plant",
  "factory workers assembled cars on a busy production line",
  "works",
  "a small green tree grew roots and leaves in the garden",
  "flora"
 ],
 [
  "answer",
  "she remembered the final answer",
  "the students solved a difficult mathematical problem together",
  "solution",
  "a reporter asked the minister about the election during an interview",
  "reply"
 ],
 [
  "drive",
  "george discussed the long drive",
  "volunteers collected donations and raised money for charity",
  "campaign",
  "a car crossed the gravel between the gate and the garage",
  "driveway"
 ],
 [
  "shot",
  "mary remembered the first shot",
  "the director filmed the actors with a moving camera",
  "scene",
  "the doctor prepared a vaccine and a clean needle",
  "injection"
 ],
 [
  "title",
  "paul lost the original title",
  "the team won the final match after a difficult season",
  "championship",
  "the lawyer confirmed ownership of the land before the sale",
  "deed"
 ],
 [
  "court",
  "tom entered the old court",
  "the garden lay inside a square surrounded by palace walls",
  "courtyard",
  "the judge heard evidence from the lawyer during the trial",
  "courtroom"
 ]
]
g=read(1094,'grammar')
filler=['it was still early in the day','a few people waited quietly','the weather changed again','nothing else happened for a while','we spoke for several minutes','everyone looked around','the sky turned gray','some time passed']
samples=[];truth=[];tick()
for i,(w,s,a,x,b,y) in enumerate(items):
    assert not set((w+' '+x+' '+y).split())&set((a+' '+b).split())
    for distance in (1,4,17,64,65):
        for neg in (0,1):
            for side,(history,out) in enumerate([(a,x),(b,y)]):
                clause=s.split()
                if neg:clause[1:2]=['did','not',propose(clause[1],'VBD',g)]
                sentences=[history]+[filler[k%len(filler)]for k in range(distance-1)]
                samples.append([j.split()for j in sentences]+[clause])
                truth.append([i,distance,neg,side,out.split()])
idx=np.random.default_rng(1645).permutation(len(samples))
assert len(idx)==400
tick()
record('source',[samples[i]for i in idx]);record('labels',[truth[i]for i in idx])
record('protocol',dict(scope='Twenty previously observed ambiguous nouns. New target clauses and histories. Intended alternatives fixed before prediction. One cue sentence, periodic neutral distractors. Same last sentence for both senses. All missing outputs count as misses. Distance 65 is outside the window.'))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
