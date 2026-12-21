"""V1773. Direct fuzzy coordinates versus a 96-dimensional projection on natural text"""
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
    assert free>82*2**30+512*2**20+5*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==950 and plan['solve_cap']==0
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
from components_ed_v1096 import unit
from usage_ed_v1754 import slices
def extract(z,o,p,mode,table):
    # p contains ordered positions, never sense labels.
    i=np.searchsorted(o,p,side='right')-1
    key=z['p'];pw=z['pw'];form=z['mark']
    idx=np.column_stack([key.astype('i2'),pw.astype('f2').view('i2')]).view('V96').ravel()
    n=len(p);D=1024 if table is None else table.shape[1]
    out=np.zeros((n,D),'f')
    for j in range(0,n,1024):
        tick()
        r=slice(j,j+1024);t=p[r];u=i[r]
        def get(k,q):
            w=z[k+'w'][q].astype('f')
            ids=z[k][q]
            if table is not None:return unit(np.einsum('ni,nij->nj',w,table[ids]))
            R=np.zeros((len(q),D),'f')
            np.add.at(R,(np.arange(len(q))[:,None],ids),w)
            return unit(R)
        if mode=='cue':out[r]=get('c',t)
        else:
            for dist in range(1,7):
                l=t+dist*mode
                valid=(l>=o[u])&(l<o[u+1])
                l=np.where(valid,l,t)
                g=form[l];gain=np.where((g==7)|(g==8),1.,np.where(g>0,.38,.55))
                out[r]+=get('p',l)*(gain*(idx[l]!=idx[t])/(dist**.65))[:,None]
            out[r]=unit(out[r])
    return out

def run():
    # Fixed training targets. The same fitted center gives one term in the score.
    a=load(1752,'observations');d=load(1753,'observations')
    src=load(1752,'scoring')['sites'];dst=load(1753,'sites')['pos']
    x=a['X'][:,288:].astype('f');z=d['X'][:,288:].astype('f')
    y=load(1752,'answers')['goal'];o=load(1752,'bank')['o']
    train=dict(load(1100,'fit'));dev=dict(load(1100,'dev'))
    tr=load(1354,'boundaries')['o'];te=load(1355,'boundaries')['o']
    g=d['group']
    cnt=np.bincount(y);log=np.log(cnt)
    blocks=slices(g)
    prior=unit(load(1113,'bank')['B'][:,96:])
    rng=np.random.default_rng(1773)
    random=unit(rng.standard_normal((1024,96),dtype='f'))
    def score(kind,table=None):
        # Compute each component's normalized position-to-sense alignment separately.
        if kind=='tag':u,v=x,z
        else:
            u=extract(train,tr,src,kind,table)
            v=extract(dev,te,dst,kind,table)
        mu=u.mean(0)
        h=np.zeros((len(cnt),u.shape[1]),'f')
        for i in range(0,len(u),1536):
            tick()
            r=slice(i,i+1536)
            np.add.at(h,y[r],unit(u[r]-mu))
        h=unit(h)
        values=[]
        for i,r in enumerate(blocks):
            if i%128==0:tick()
            values.append(unit(v[r]-mu)@h[o[i]:o[i+1]].T)
        return values
    tag=score('tag');results={};channels={}
    for code,table in [('compressed',prior),('members',None),('random',random)]:
        for field,m in [('cue','cue'),('left',-1),('right',1)]:
            channels[field,code]=score(m,table)
    def evaluate(key,c,l,r):
        out=np.empty(len(dst),'i')
        for i,ix in enumerate(blocks):
            if not len(ix):continue
            v=.49*tag[i]
            for channel,mode in [('cue',c),('left',l),('right',r)]:
                if mode:v=v+channels[channel,mode][i]
            out[ix]=o[i]+np.argmax(log[o[i]:o[i+1]]+5*v/3.49,1)
        results[key]=out
        tick()
    for code in ['compressed','members','random']:
        evaluate(code,code,code,code)
        evaluate(code+'_sides',None,code,code)
    evaluate('new_cue','members','compressed','compressed')
    evaluate('new_sides','compressed','members','members')
    evaluate('new_right','compressed','compressed','members')
    save('decisions',pred=np.column_stack(list(results.values())))
    record('protocol',dict(methods=list(results),types=len(cnt),prior_strength=1,channel_total=3.49))
run()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
