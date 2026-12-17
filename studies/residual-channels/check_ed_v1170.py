"""V1170. Lock second, untouched diagnostic with eighteen different names and objects, question, contrast, time, role, count and 36-event inputs. English only. No fit."""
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

# Prespecified held diagnostic formulas. Test inputs only, never use to estimate parameters.
names='Bernie Helen Diana Stanley Jake Bruno Ellie Milton Rex Clyde Olivia Simon Mason Edward Ruby Noah Tony Gabriel'.split()
things='marble piano fork rug orchid brush compass shovel drum pineapple violin cart tunnel castle sock sled lemon quilt'.split()
verbs='choose borrow check see clean deliver'.split()
people='meet help thank follow'.split()
old={w.lower()for s in read(1157,'source')for w in s}
seen=set(read(1114,'vocab'))|set(w for s in read(1093,'train_tags')for w,_ in s)
bank=set(read(1096,'roots'))
assert len(names)==len(things)==18
assert all(w.lower()in bank-seen-old for w in names+things)
assert all(w in bank-old for w in people+verbs)
lines=[];labels=[]
def emit(j,kind,events,sep='and',q=False):
    parts=[];rr=[]
    for e in events:
        if parts:parts.append(sep)
        attrs={};words=[]
        for k,x in e:
            assert k not in attrs;attrs[k]=len(parts)
            parts.append(x);words.append(x.lower())
        rr.append(dict(head=[attrs[k]for k in ('S','V','O')],attributes=attrs,expect=words))
    parts[0]=parts[0].capitalize()
    parts.append('?'if q else '.')
    lines.append(parts)
    labels.append(dict(base=j,variant=kind,group='fresh',events=rr))
def group(j,variant=0):
    s=names[j%18];p=names[(j+7)%18];o=things[(5*j+7)%18];v=verbs[j%6]
    t='yesterday' if not variant else 'today'
    q='six' if not variant else 'seven'
    a='would' if j%2 else 'could'
    return s,p,o,v,t,q,a
for j in range(18):
    guard()
    for b in (0,1):
        s,p,o,v,t,q,a=group(j,b)
        sv=[('S',s),('A',a)]
        emit(j,'inversion%d'%b,[(sv[::-1]if b else sv)+[('V',v),('D','the'),('O',o)]],q=b)
        emit(j,'negation%d'%b,[sv+([('N','not')]if b else [])+[('V',v),('D','the'),('O',o)]])
        emit(j,'reverse%d'%b,[[('S',p if b else s),('A','may'),('V',people[j%4]),('O',s if b else p)]])
        emit(j,'quantity%d'%b,[[('S',s),('A','must'),('V','count'),('Q',q),('O',o+('es'if o.endswith(('sh','ss'))else 's'))]])
        emit(j,'time%d'%b,[[('S',s),('V','saw'),('D','the'),('O',o),('T',t)]])
        emit(j,'front%d'%b,[[('T',t),('S',s),('V','saw'),('D','the'),('O',o)]])
        emit(j,'wh%d'%b,[[('F','why'),('A','would'),('S',s)]+([('N','not')]if b else [])+[('V',v),('D','the'),('O',o)]],q=True)
        emit(j,'dual%d'%b,[[('S',sub),('A','would')]+([('N','not')]if j0==b else [])+[('V',people[j%4]),('O',obj)] for j0,(sub,obj)in enumerate([(s,p),(p,s)])],sep='but')
    for length in [9,36]:
        items=[]
        for h in range(length):
            s,p,o,v,t,q,a=group(j+h,h%2)
            items.append([('S',s),('A',a)]+([('N','not')]if (h+j)%4==0 else [])+[('V',v),('D','the'),('O',o),('T','tomorrow' if (j+h)%3 else 'today')])
        emit(j,'long%d'%length,items)
# Some canonical minimal pairs share the same affirmative sentence.
assert len(lines)==324
train={' '.join(s).lower()for s in read(1093,'train_words')}
panel=[' '.join(s).lower()for s in lines]
assert not train.intersection(panel)
record('source',lines);record('targets',labels)
record('scope',dict(sentences=len(lines),unique=len(set(panel)),events=sum(len(x['events'])for x in labels),max_len=max(map(len,lines)),total=sum(map(len,lines)),held_people=18,held_objects=18,raw_training_overlap=0,previous_content_overlap=0,seen_distributional_entries=True,documentation='English synthetic paired controls. Front and wh are new construction families versus V1157. No claim of complete family holdout versus the web corpus.'))


guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
