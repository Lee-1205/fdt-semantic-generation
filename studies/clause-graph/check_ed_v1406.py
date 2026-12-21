"""V1406. Decode numeric fuzzy components. Intervene on root vectors before inflection, keeping the grammatical setting."""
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
    assert free>105*2**30+20*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==40 and plan['solve_cap']==0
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
from concord_ed_v1321 import read_all
from operator_ed_v1327 import attach
from lexeme_ed_v1224 import realize
from family_ed_v1405 import recover,setup
from components_ed_v1096 import unit
g=read(1094,'grammar');tools=setup(g,read(1119,'spell'));roots=read(1096,'roots')
W=load(1096,'model')['lex'];R=load(1222,'map')['R']
def components(a,mark):
    tick()
    assert a.shape==(len(mark),2,192)
    out=[None]*len(mark)
    ix=np.flatnonzero(mark)
    if not len(ix):return out
    scores=unit(a[ix].reshape(-1,192)@R)@W.T
    assert np.isfinite(scores).all()
    row=np.arange(len(scores));win=scores.argmax(1)
    mx=scores[row,win];scores[row,win]=-2
    ok=(mx>.70)&(mx-scores.max(1)>.02)
    for j,i in enumerate(ix):
        l=2*j;r=l+1
        if not ok[r]:continue
        right=recover(roots[win[r]],g['tags'][mark[i]],g['tags'],tools)
        if not a[i,0].any():out[i]=right
        elif ok[l]:out[i]=roots[win[l]]+right
    return out
B=load(1399,'model')['basis'];names=read(1399,'words')
for name in ['dev','transfer']:
    t=dict(load(1400,name+'_edges'))
    z=dict(load(1403,name+'_semantic'));style=dict(load(1403,name+'_style'))
    tag=dict(load(1403,name+'_grammar'))
    y=attach(z,read_all(z,style,load,read,guard,tick)['plain'],tag['level'])
    c=dict(load(1405,name+'_components'))
    assert set(c)=={'vec','mark'}
    a=c['vec'];mark=c['mark'];take=np.flatnonzero(mark)
    base=y
    assert not any(y['values'][k] for k in take)
    y=realize(z,base,components(a,mark))
    alt=a.copy();alt[take,1]=np.roll(a[take,1],1,axis=0)
    change=realize(z,base,components(alt,mark))
    dropped=realize(z,base,components(a*0,mark))
    assert dropped==base
    def emit(post):
        order=[]
        for i,(l,r)in enumerate(zip(z['offset'],z['offset'][1:])):
            q=y['order'][i].copy()
            for k in np.flatnonzero(post[l:r]):
                assert z['kind'][l+k]==20
                q.remove(int(k))
                last=max(q.index(j)for j in q if j==2 or z['kind'][l+j]>=21)
                q.insert(last+1,int(k))
            order.append(q)
        tick()
        return realize(z,dict(y,order=order),[None]*len(y['values']))
    new=emit(tag['post'])
    record(name,dict(plain=new,intervene=change,absent=dropped,neutral=y,flip=emit((z['kind']==20)&~tag['post'])))
    def join(V,f):
        tick();sim=V@B.T
        tags=[names[k]if v>.99 else None for k,v in zip(sim.argmax(1),sim.max(1))]
        lines=[]
        for (l,r),word,b in zip(t['nodes'],tags,f):
            if not(word and new['out'][l]and new['out'][r]):lines.append(None);continue
            if not b:lines.append(' '.join([new['out'][l],word,new['out'][r]]));continue
            prefix=[];clauses=[]
            for k in (l,r):
                j=z['offset'][k];v=[]
                for q in new['order'][k]:
                    (prefix if tag['intro'][j+q]else v).append(new['values'][j+q])
                clauses.append(v)
            lines.append(' '.join(prefix+[word]+clauses[0]+[',']+clauses[1]))
        return dict(operator=tags,language=lines)
    record(name+'_linked',dict(normal=join(t['V'],t['front']),flip=join(t['V'],~t['front']),zero=join(t['V']*0,t['front'])))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')