"""V1710. Fresh disjoint-patient event panel with paired date and polarity histories"""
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
from itertools import product
import random
filler=["a woman closed the window before leaving home","the sun rose above the distant hills","an old man stood near the entrance","a group of children played in the garden","people walked down the street in silence","the market opened at the usual hour","several students went back to school","a light rain began to fall","the road crossed a narrow stream","the driver stopped the bus near the station","a little girl looked up at the sky","a tall tree grew beside the house","a few neighbors came to visit","nobody knew exactly what happened next","the family ate lunch together","a woman bought some bread at the store","we followed a path across the grass","a dog slept under the table","the clock on the wall was slow","a boy carried water in a glass bottle","some visitors took pictures of the old town","the workers finished early that day","two young men waited for a train","the noise in the room slowly faded","the house had a wide door","a bird landed on a wooden fence","the meeting began a little late","somebody turned on the radio","the shop was open until six","a woman placed a cup on a shelf","the wind carried the leaves across the road","a child climbed into the car","the sun disappeared behind a cloud","no one wanted to leave yet","the kitchen was warm and bright","the river moved slowly between the trees","a farmer returned from the village","two friends sat together near the door","the teacher called the children inside","a horse stood near the water","the streets were quiet again","the manager looked at his watch","we crossed a bridge on the way back","the little boy was tired","people talked about the weather","she stopped to look at the flowers","some older men were playing cards","the building had several rooms","the afternoon passed without trouble","a neighbor brought a basket of fruit","a man in a dark coat waved","the lights came on in the street","a cold evening followed the warm day","the people in the house were still awake","a young woman spoke to her sister","the last train left the city","a small boat moved slowly across the lake","a couple walked home together","the gate was closed for the night","the room grew dark","the moon appeared over the trees","someone moved a chair near the wall","a man read a book in bed","the town finally became quiet"]
names=['sarah felix','martin vincent','oscar ken','mike thomas','louis benjamin','joan douglas','victor sara','ellen johnny','brad max','judy perry','noah pat','albert dean']
themes=['short games:long races:small projects:big parties','high prices:low taxes:small fees:large bills','white notes:blue cards:red letters:green files','old books:new toys:yellow shirts:gray coats','large trucks:small boats:white cars:red bikes','old houses:new hotels:small schools:large stores','new plans:old proposals:private projects:public programs','green balls:blue boxes:yellow bags:white hats','emma:lucas:sean:oliver','tim:alex:joy:edgar','robin:franklin:andy:anna','sandra:bob:philip:ben']
verbs=['begin began begun:finish finished finished','raise raised raised:lower lowered lowered',
 'send sent sent:receive received received','keep kept kept:discard discarded discarded',
 'examine examined examined:repair repaired repaired','enter entered entered:leave left left',
 'approve approved approved:cancel canceled canceled','lift lifted lifted:drop dropped dropped',
 'hurt hurt hurt:help helped helped','watch watched watched:ignore ignored ignored',
 'defend defended defended:blame blamed blamed','call called called:visit visited visited']
alternate=['start','increase','mail','retain','inspect','exit','authorize','raise','injure','observe','protect','phone']
alt_v=[0]*12;alt_v[5]=1
irrelevant=['win','pay','hide','collect','count','sell','support','paint','hire','arrest','praise','employ']
rng=random.Random(22121710)
times=['today','yesterday'];numbers=['four','five']
positions=[0,1,63,64,127,128,192,255,256,384,448,449,483,510,511,512]
docs=[];asks=[];labels=[];history=[]
for g,name in enumerate(names):
    rngs=list(product(range(2),repeat=4));rng.shuffle(rngs)
    # For a fixed actor, predicate and polarity the two dates must refer to different patients.
    assignment={k:rng.sample(range(4),4) for k in product(range(2),repeat=2)}
    counts={k:rng.randrange(2)for k in product(range(2),repeat=3)}
    voices=[0,1]*8;rng.shuffle(voices)
    for swap in [0,1]:
        doc=[filler[(j+g*3)%len(filler)]for j in range(513)]
        items=[]
        for site,(a,v,t,n),voice in zip(positions,rngs,voices):
            subject=name.split()[a];base,past,part=verbs[g].split(':')[v].split()
            when=times[t^swap]
            count=counts[a,v,n];patient=themes[g].split(':')[assignment[a,v][2*t+n]]
            obj='the '+numbers[count^t]+' '+patient if g<8 else patient
            neg='not ' if n else ''
            if voice:line=obj+(' were ' if g<8 else ' was ')+neg+part+' by '+subject+' '+when
            else:line=subject+' '+('did not '+base if n else past)+' '+obj+' '+when
            doc[site]=line
            items.append(dict(actor=subject,base=base,past=past,part=part,negative=n,time=when,patient=obj,voice=voice,pos=site))
        for a,v,t,n in product(range(2),repeat=4):
            sub=name.split()[a];base=verbs[g].split(':')[v].split()[0]
            q=('which items' if g<8 else 'who')+' did '+sub+' '+('not ' if n else '')+base
            q=(times[t]+' '+q) if (g+v+a)%2 else (q+' '+times[t])
            asks.append((len(docs),q))
            labels.append(dict(group=g,world=swap,key=[sub,base,times[t],n],kind='one'))
            if v==alt_v[g]:
                for kind,word in [('related',alternate[g]),('unrelated',irrelevant[g])]:
                    query=' '.join(word if z==base else z for z in q.split())
                    asks.append((len(docs),query))
                    labels.append(dict(group=g,world=swap,key=[sub,base,times[t],n],kind=kind))
        docs.append(doc);history.append(items)
    # Deleting one event then giving its date to the rival makes one absent and one conflicting key.
    tmp=docs[-1].copy();old=history[-1];first=old[0]
    rival=next(z for z in old if all(z[k]==first[k]for k in ('actor','base','negative'))and z['time']!=first['time'])
    k=first['pos'];tmp[k]=tmp[k].replace(first['time'],rival['time'])
    for m,kind in [(first,'missing'),(rival,'conflict')]:
        query=('which items' if g<8 else 'who')+' did '+m['actor']+' '+('not ' if m['negative']else '')+m['base']+' '+m['time']
        asks.append((len(docs),query))
        labels.append(dict(group=g,world=2,key=[m['actor'],m['base'],m['time'],m['negative']],kind=kind))
    docs.append(tmp);history.append([dict(x,time=rival['time'])if x['pos']==k else x for x in old])
pool=sorted(set(sum(docs,[]))|set(x for d,x in asks));rng.shuffle(pool)
codes={q:k for k,q in enumerate(pool)}
rows=[s.split()for s in pool]
for evs in history:
    assert len({(x['actor'],x['base'],x['patient'].split()[-1]) for x in evs})==len(evs)==16
    assert not any(u['actor']==v['actor'] and u['base']==v['base'] and u['time']==v['time'] and u['patient']==v['patient'] and u['negative']!=v['negative'] for u in evs for v in evs)
assert len(docs)==36 and all(len(d)==513 for d in docs)and len(labels)==len(asks)==792
assert all(len(set(d))>=74 for d in docs)
assert not set(sum(docs,[]))&set(s for _,s in asks)
tick()
record('source',dict(sentences=rows,docs=[[codes[s]for s in d]for d in docs],queries=[[d,codes[q]]for d,q in asks]))
record('labels',dict(queries=labels,events=history))
record('protocol',dict(sentences=len(rows),tokens=sum(map(len,rows)),questions=len(labels),document_length=513,positions=positions))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
