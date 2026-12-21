"""V1466. Make anonymous clause packets, no raw strings or positions to D, fail closed on overlapping spans."""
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
    assert free>105*2**30+12*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==7 and plan['solve_cap']==0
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
from lexical_ed_v1166 import lookup
from link_ed_v1463 import Evidence
g=read(1094,'grammar');index={w:i for i,w in enumerate(read(1096,'roots'))}
code=dict(load(1165,'codes'));B=load(1113,'bank')['B'];cls=read(1144,'classes')
stats={}
# Twelve dependent fields across the six core roles. Each holds zero to three projected values.
for name,v,t in [('dev',1093,'dev_words'),('transfer',1121,'words'),('probe',1458,'source')]:
    tick()
    obs=dict(load(1465,name));rows=obs['rows'][obs['select']]
    a=Evidence(dict(load(1464,'full'))if name=='probe' else dict(load(1462,name)),cls)
    lines=read(v,t)
    assert np.array_equal(a.o,np.r_[0,np.cumsum([len(z) for z in lines])])
    P=lookup(lines,a.g,g,index,code,B,guard)
    vec=np.column_stack([P,np.eye(49,dtype='f')[a.g]])
    core=vec[rows];extra=np.zeros((len(rows),6,2,3,241),'f');overflow=np.zeros(len(rows),'?')
    coarse=np.asarray(cls['pos'])[a.F[:,53:].argmax(1)]
    label=np.asarray(cls['rel'])[a.F[:,2:53].argmax(1)]
    tag=np.array(g['tags'])[a.g]
    choices=[]
    for i,row in enumerate(rows):
        guard()
        u,p,k,s,q,r=row
        for j,h in enumerate(row):
            if j==2:continue
            begin=[max(a.lb[u],u-5),u+1,k,k+1,s+1,q+1][j]
            left=[]
            for b in range(h-1,begin-1,-1):
                arc=a.arc(b,h)
                if j in (0,3,5):
                    if tag[b]in ('DT','PRP$','PDT','JJ','JJR','JJS','CD','POS') or label[b]in ('amod','det','nmod:poss','nummod','compound','flat') and arc>.06:
                        left.append(b)
                    else:break
                elif tag[b]in ('RB','RBR','RBS','MD','RP','TO') or coarse[b] in ('AUX','ADV','PART') or label[b] in ('aux','cop','advmod') and arc>.08:
                    left.append(b)
                else:break
            left=left[::-1]
            right=[]
            if j==4:
                for b in range(q+1,r):
                    if label[b]in ('advmod','compound:prt') and a.arc(b,q)>.15:right.append(b)
                    else:break
            for side,seq in enumerate([left,right]):
                if len(seq)>3:overflow[i]=True
                for m,b in enumerate(seq[:3]):
                    extra[i,j,side,m]=vec[b];choices.append([i,j,side,m,b])
    check=np.asarray(choices,dtype='i').reshape(-1,5)
    for i,row in enumerate(rows):
        extras=check[check[:,0]==i,-1]
        if len(np.unique(np.r_[row,extras]))!=len(extras)+6:overflow[i]=True
    tick()
    save(name,core=core,extra=extra,overflow=overflow)
    save(name+'_audit',rows=rows,fields=check)
    stats[name]=dict(n=len(rows),unknown=int((~core[:,:,:192].any(2)).sum()),extras=len(check),overflow=int(overflow.sum()))
record('report',stats)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
