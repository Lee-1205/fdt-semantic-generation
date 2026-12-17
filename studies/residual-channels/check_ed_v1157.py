"""V1157. Predeclare finite source-only diagnostics: held nouns and people, inversion, polarity, crossed scope, reversal, time, quantity, boundaries. No model."""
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
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==0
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

# Register before reading new predictions. Purpose-built controlled English. No oracle passed into encoding.
old='Paul John Mike Mary Lisa Linda Brian Tom James Anne David Sarah'.split()
new='Luke Alice Amber Hector Hazel Oscar Eve Walter Sophia Clara Jasmine Monica'.split()
void='Nora Clint Isabel Zoe Rita Derek Chelsea Ella'.split()
have='book ticket letter message bottle key camera card bag file photo chair'.split()
novel='kite folder balloon pebble mug rope helmet lantern kettle whistle vase ladder'.split()
outside='easel placemat maraca tambourine pulley spool skillet tumbler'.split()
verbs='bring buy keep move find sell take collect'.split()
number='two three four five'.split()
v=set(read(1114,'vocab'));roots=read(1096,'roots');B=set(roots)
L=set(w for s in read(1093,'train_tags')for w,_ in s)
assert all(t.lower()in v&B for t in old+have)
assert all(t.lower()not in v|L and t.lower()in B for t in new+novel)
assert all(t+'s'not in v for t in novel)
assert all(t.lower()not in v|L|B for t in void+outside)
src=read(1093,'train_words')
seen={' '.join(w).lower() for w in src}
inputs=[];answers=[];morph=[];gen=[]
def line(group,i,typ,fragments,sep='and',query=False):
    sent=[];events=[]
    for j,items in enumerate(fragments):
        if j:sent.append(sep)
        y=[];pos={};base=len(sent)
        for tag,word in items:
            pos[tag]=len(sent);sent.append(word);y.append(word.lower())
        events.append(dict(head=[pos[k]for k in ['S','V','O']],expect=y,attributes=pos))
    sent[0]=sent[0][0].upper()+sent[0][1:]
    sent.append('?'if query else '.')
    assert ' '.join(sent).lower()not in seen
    inputs.append(sent)
    answers.append(dict(group=group,base=i,variant=typ,events=events))
def phrase(s,m,v,o,q=None,t=None,neg=False,inv=False,det=False):
    parts=[('S',s),('A',m)]
    if inv:parts.reverse()
    if neg:parts.append(('N','not'))
    parts.append(('V',v))
    if det:parts.append(('D','the'))
    if q:parts.append(('Q',q))
    parts.append(('O',o))
    if t:parts.append(('T',t))
    return parts
for group,people,things in [('known',old,have),('person',new,have),('object',old,novel),('both',new,novel),('missing',void,outside)]:
    for i in range(len(people)*2):
        guard()
        n=len(people);s=people[i%n];other=people[(i+1)%n];o=things[(5*i+i//n)%n];v0=verbs[(i+3*(i//n))%8]
        m=['will','could','should','can'][i%4];q=number[(i//2)%4]
        for a in [0,1]:
            for b in [0,1]:
                line(group,i,'modal%d%d'%(a,b),[phrase(s,m,v0,o,det=True,neg=b,inv=a)],query=a)
        for j in range(2):
            line(group,i,'quantity%d'%j,[phrase(s,m,v0,o+'s',q=number[(i//2+j)%4])])
            line(group,i,'time%d'%j,[phrase(s,'could',v0,o,det=True,t=['today','tomorrow'][j])])
        if group in ('known','both','missing') and i<n:
            for j in range(2):
                line(group,i,'reverse%d'%j,[phrase(other if j else s,'will','call',s if j else other)])
                line(group,i,'dual%d'%j,[phrase(s,'will','call',other,neg=j),phrase(other,'will','call',s,neg=not j)],sep='but')
            if i<n:
                for length in (5,12):
                    cs=[phrase(people[(i+j)%n],'will',verbs[(i+j)%8],things[(i+3*j)%n]+'s',q=number[(i+j)%4],t=['today','tomorrow'][j%2],neg=j%3==0) for j in range(length)]
                    line(group,i,'long%d'%length,cs)
assert max(map(len,inputs))<159
from collections import Counter
tot=Counter(r['group']for r in answers);duplicates=len(inputs)-len(set(tuple(x)for x in inputs))
record('source',inputs);record('targets',answers)
record('scope',dict(groups=dict(tot),rows=len(inputs),duplicates=duplicates,events=sum(len(q['events'])for q in answers),tokens=sum(map(len,inputs)),longest=max(map(len,inputs)),exact=False,denoise=False,
    seen_training_sentences=0,pretraining_overlap='unknown',condition='P and C live, K_E null; matched quantity, time, polarity, inversion, reversal and swapped scope. No examples may be admitted to training.'))


guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
