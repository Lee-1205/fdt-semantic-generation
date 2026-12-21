"""V1670. Separate noun and subject panel with reporting verbs and adverbial prefaces. Pair all controls."""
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
    assert free>82*2**30+512*2**20+6*2**20,('disk',free)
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
  "book",
  "susan examined the old book",
  "the clerk entered every payment in the official accounts",
  "record",
  "the library had a printed novel with a leather cover",
  "volume"
 ],
 [
  "tie",
  "charles noticed the new tie",
  "the two families became close after the wedding",
  "link association",
  "the man wore a blue silk strip under his shirt collar",
  "necktie"
 ],
 [
  "ground",
  "elizabeth examined the new ground",
  "the farmer planted seeds in a dark garden near the river",
  "soil earth",
  "the lawyer offered an explanation for rejecting the claim",
  "reason"
 ],
 [
  "step",
  "david noticed the last step",
  "the carpenter repaired a wooden stairway leading to the attic",
  "stair",
  "the government adopted a new policy to reduce prices",
  "measure"
 ],
 [
  "issue",
  "jack discussed the current issue",
  "the committee debated an important political question",
  "topic",
  "the magazine appeared every month with a new cover",
  "number"
 ],
 [
  "play",
  "ruth described the last play",
  "the actors performed a tragedy on the stage",
  "drama",
  "the football team passed the ball across the field",
  "maneuver"
 ],
 [
  "cover",
  "william removed the heavy cover",
  "a child was sleeping under a thick wool cloth in bed",
  "blanket",
  "the cook lifted the metal lid from the pot",
  "top"
 ],
 [
  "house",
  "carol described the famous house",
  "the audience waited for the actors and the curtain rose",
  "theater",
  "the king and his descendants ruled for many years",
  "family"
 ],
 [
  "store",
  "richard checked the local store",
  "the merchant sold shoes to customers in the village",
  "shop",
  "the army kept a large supply of food for winter",
  "stock"
 ],
 [
  "hand",
  "helen examined the strange hand",
  "the letters on the page were written in a difficult style",
  "handwriting",
  "the doctor examined the broken fingers and the wrist",
  "mitt"
 ],
 [
  "job",
  "henry discussed the new job",
  "the company employed a full time engineer for a salary",
  "occupation",
  "the worker had to complete a repair before lunch",
  "task"
 ],
 [
  "part",
  "betty described the small part",
  "the actor appeared briefly in the comedy on stage",
  "role",
  "the mechanic replaced a broken wheel inside the machine",
  "component piece"
 ]
]
g=read(1094,"grammar")
filler=[
 "a woman closed the window before leaving home",
 "the sun rose above the distant hills",
 "an old man stood near the entrance",
 "a group of children played in the garden",
 "people walked down the street in silence",
 "the market opened at the usual hour",
 "several students went back to school",
 "a light rain began to fall",
 "the road crossed a narrow stream",
 "the driver stopped the bus near the station",
 "a little girl looked up at the sky",
 "a tall tree grew beside the house",
 "a few neighbors came to visit",
 "nobody knew exactly what happened next",
 "the family ate lunch together",
 "a woman bought some bread at the store",
 "we followed a path across the grass",
 "a dog slept under the table",
 "the clock on the wall was slow",
 "a boy carried water in a glass bottle",
 "some visitors took pictures of the old town",
 "the workers finished early that day",
 "two young men waited for a train",
 "the noise in the room slowly faded",
 "the house had a wide door",
 "a bird landed on a wooden fence",
 "the meeting began a little late",
 "somebody turned on the radio",
 "the shop was open until six",
 "a woman placed a cup on a shelf",
 "the wind carried the leaves across the road",
 "a child climbed into the car",
 "the sun disappeared behind a cloud",
 "no one wanted to leave yet",
 "the kitchen was warm and bright",
 "the river moved slowly between the trees",
 "a farmer returned from the village",
 "two friends sat together near the door",
 "the teacher called the children inside",
 "a horse stood near the water",
 "the streets were quiet again",
 "the manager looked at his watch",
 "we crossed a bridge on the way back",
 "the little boy was tired",
 "people talked about the weather",
 "she stopped to look at the flowers",
 "some older men were playing cards",
 "the building had several rooms",
 "the afternoon passed without trouble",
 "a neighbor brought a basket of fruit",
 "a man in a dark coat waved",
 "the lights came on in the street",
 "a cold evening followed the warm day",
 "the people in the house were still awake",
 "a young woman spoke to her sister",
 "the last train left the city",
 "a small boat moved slowly across the lake",
 "a couple walked home together",
 "the gate was closed for the night",
 "the room grew dark",
 "the moon appeared over the trees",
 "someone moved a chair near the wall",
 "a man read a book in bed",
 "the town finally became quiet"
]
assert len(set(filler))==64

verbs='explained reported mentioned thought stated argued'.split()
lead=['yesterday','at noon','in the morning']
samples=[];truth=[];audit=[];tick()
for i,(w,text,a,x,b,y) in enumerate(items):
    assert not set((w+' '+x+' '+y).split()) & set((a+' '+b).split())
    actor=text.split()[0];other=items[(i+1)%len(items)][1].split()[0]
    assert actor!=other
    for order in (0,1):
        for neg in (0,1):
            for prefix in (0,1):
              for side in (0,1):
                clause=text.split()
                if neg:clause[1:2]=['did','not',propose(clause[1],'VBD',g)]
                sentences=[filler[j].split()for j in np.random.default_rng(1670+i).permutation(64)]
                addresses=[]
                for meaning,row in enumerate([a,b]):
                    name=actor if meaning==side else other
                    loc=(meaning^order)*63
                    sentences[loc]=(lead[i%3].split() if prefix else [])+[name,verbs[i%6],'that']+row.split()
                    addresses.append(loc)
                samples.append(sentences+[clause])
                truth.append([4*i+2*prefix+order,64,neg,side,[x,y][side].split()])
                audit.append([addresses[side],addresses[1-side]])
idx=np.random.default_rng(1670).permutation(len(samples))
assert len(idx)==192
tick()
record('source',[samples[i]for i in idx]);record('labels',[truth[i]for i in idx])
record('link_score',[audit[i]for i in idx])
record('protocol',dict(scope='Paired identical histories except speakers exchanged between opposed cues at 1 and 64. Same bag of words, same target. Both placements, both polarities. New noun panel, existing training inventory required. Test both no lead and temporal lead. Fixed two readers before authoring. Primary speaker without frequency compared with peak and nearest.'))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
