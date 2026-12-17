"""V1216. V1215. Precommit scope contrasts with held subjects and objects. No tuning on this file."""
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

# Short workers wait for explicit identity capture before sampling data.
for _ in range(100):
    guard()
    status=json.loads((root/'cpu_preflight_owned/state.json').read_text(encoding='utf-8-sig'))
    if status.get('actual',{}).get('identity_verified') and status['actual']['ProcessId']==os.getpid():break
    time.sleep(.05)
else:raise RuntimeError('no verified identity')



def build():
    past=set();seen=set()
    for ver,k in [(1093,'train_words'),(1157,'source'),(1170,'source'),(1178,'source'),(1186,'source'),(1195,'source'),(1199,'fit_source'),(1199,'source'),(1211,'source'),(1093,'dev_words'),(1121,'words')]:
        guard()
        a=read(ver,k)
        past.update(tuple(x.lower()for x in s)for s in a)
        if k not in ('dev_words','words'):seen.update(x.lower()for s in a for x in s)
    people='Dora Dawn Ron Ida'.split()
    nouns='bracelet pamphlet carton scarf stapler album telescope appliance jewel plaque backpack napkin typewriter skateboard clipboard eraser manuscript envelope'.split()
    assert all(x.lower() in set(read(1096,'roots'))-seen for x in people+nouns)
    rows=[];targets=[]
    def push(group,variant,n,s,events):
        rows.append(s)
        targets.append(dict(group=group,variant=variant,base=n,events=events))
    def ref(s,i,j,k,off=0):
        return dict(head=[off+z for z in (i,j,k)],attributes={str(r):off+r for r in range(len(s))},expect=[u.lower()for u in s])
    def one(group,variant,n,s,a,v,b,q):
        s=s.copy();s[0]=s[0].capitalize()
        push(group,variant,n,s+['?'if q else '.'],[ref(s,a,v,b)])
    actions='check find move keep inspect replace bring hide buy carry return notice'.split()
    adv='always often usually sometimes deliberately regularly'.split()
    for i in range(288):
        p=people[i%4];o=nouns[(i//4+i//72)%18]
        m=['would','could','should','might'][(i//8+i//72)%4]
        v=actions[(i//3+i//24)%12];ad=adv[(i//12+i//72)%6]
        q=i//72;lead=[[p,m],[m,p],['why',m,p],['how',m,p]][q]
        for r,mid in enumerate([['not',ad],[ad,'not']]):
            u=lead+mid+[v,'the',o]
            one('scope','scope'+str(r),i,u,lead.index(p),len(lead)+2,len(u)-1,q)
        tail=[v,'the',o]
        u=[p,m,'still','not']+tail
        for k,arr in enumerate([[p,m,'still','not'],[p,m,'not','still']]):
            if i<72:one('continued','state'+str(k),i,arr+tail,0,4,6,False)
        for k in (0,1):
            if i<144:
                s=(['only']if not k else [])+[p,m,v]+(['only']if k else [])+['the',o]
                one('focus','focus'+str(k),i,s,s.index(p),s.index(v),len(s)-1,False)
    # Unambiguous relational and numerical controls with different constructions.
    for i in range(72):
        a=people[i%4];b=people[(i+1+i//4%3)%4];verb=['help','trust','warn','support','protect','invite'][i//12]
        aux=['can','will','should'][i//4%3];temporal=['today','tomorrow'][i//2%2]
        for n in (0,1):
            x,y=(a,b)if n==0 else (b,a)
            one('actors','actors'+str(n),i,[x,aux,'often',verb,y,temporal],0,3,4,False)
            one('amount','amount'+str(n),i,[a,aux,'count',['two','seven'][n],('scarves' if nouns[i//4]=='scarf' else nouns[i//4]+'s'),temporal],0,2,4,False)
    assert len(set(map(tuple,rows)))==len(rows)==1296
    # Re-use short clauses exactly, and preserve the paired history tests separately.
    def many(sel,key,i):
        x=[];ev=[]
        for j in sel:
            if x:x+=['and']
            q=rows[j][:-1];h=targets[j]['events'][0]['head']
            ev.append(ref(q,*h,off=len(x)));x+=q
        push('reuse',key,i,x+['.'],ev)
    pool=[j for j,s in enumerate(rows)if s[-1]=='.'and targets[j]['group']in ('scope','amount','actors')]
    for k in range(3):many([pool[(i*17+k*41)%len(pool)]for i in range(128)],'chain',k)
    for k in range(16):
        for n in range(2):
            many([pool[32+2*k+n]],'history'+str(n),k)
            many([pool[k]],'repeat'+str(n),k)
    assert not past&{tuple(v.lower()for v in s)for s in rows}
    record('source',rows);record('targets',targets)
    record('stats',dict(rows=len(rows),unique=len(set(map(tuple,rows))),atomic_unique=len(set(map(tuple,rows[:1296]))),events=sum(len(t['events'])for t in targets),tokens=sum(map(len,rows)),longest=max(map(len,rows))))
    
build()
for item in ('source','targets','stats'):
    assert sha(root/(item+'.json'))==sha(loc(1215,item+'.json'))

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
