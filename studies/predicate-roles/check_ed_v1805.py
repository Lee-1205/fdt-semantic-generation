"""V1805. Save the frozen gated comparison under the support field"""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from memory_ed_v1799 import Watch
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
    assert free>82*2**30+512*2**20+12*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==350 and plan['solve_cap']==0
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
from context_verb_ed_v1752 import features,addresses
from posterior_ed_v1761 import columns,predict
from usage_ed_v1754 import slices
def test():
    z=dict(load(1100,'dev'));B=load(1113,'bank')['B'];b=dict(load(1355,'boundaries'))
    H=dict(load(1761,'decoder'));g=addresses(z,H,tick)
    p=np.flatnonzero(g>=0);k=g[p];o=H['o']
    X=features(z,b['o'],p,B,tick).astype('f2').astype('f')
    peer=np.arange(len(p))
    for u in slices(k):
        for i in np.unique(z['mark'][p[u]]):
            w=u[z['mark'][p[u]]==i]
            peer[w]=np.roll(w,len(w)//2)
    assert np.array_equal(np.sort(peer),np.arange(len(peer))) and np.array_equal(k,k[peer])
    M=load(1764,'weights')['matrix']
    F,begin,j,row,tags=columns(H,X,k,o,tick)
    sides=load(1776,'sides')
    new=np.column_stack([sides[s+'_dev']for s in ['left','right']])
    assert new.shape==(len(j),12) and tags[15:27]==['left']*6+['right']*6
    pred={}
    D=F.copy()
    D[:,15:27]=new
    A=np.column_stack([F,new])
    model=dict(load(1777,'weights'))
    from objects_ed_v1801 import init,features as near,columns as arguments
    ext=init(load);h=near(ext,dict(load(1775,'dev')),tick)
    extra=arguments(ext,h,j,row,tick)
    assert extra.shape==(len(j),4) and np.array_equal(j,j[begin[peer[row]]+np.arange(len(j))-begin[row]])
    prior=dict(load(1210,'frequencies'))
    lookup=load(1758,'scoring')['f']
    v=lookup[o[k]]
    n=prior['total'][v];count=prior['trans'][v]
    # Setting a gate on historical valency estimates and distance. No per-verb exceptions.
    ratio=(count+1)/(n+2)
    allowed=(n>=10)&(ratio>=.5)&(h[:,0]>=0)
    win=load(1775,'dev')['idx'][:,6:]
    distance=(win==h[:,0,None]).argmax(1)+1
    close=allowed&(distance<=3)
    add=A@model['add_standard']
    w=load(1801,'weights')['both']
    combined=np.column_stack([A,extra])@w
    def choose(cost):return predict(cost[:,None],begin,j,np.ones(1))
    pred=dict(old=choose(add),both=choose(combined))
    for name,mask in [('licensed',allowed),('local',close)]:
        pred[name]=choose(np.where(mask[row],combined,add))
        row_only=add+extra[:,:2]@w[45:47]
        pred[name+'_right']=choose(np.where(mask[row],row_only,add))
        pred[name+'_null']=choose(np.where(mask[row],A@w[:45],add))
    save('results',pos=p,group=k,pred=np.column_stack(list(pred.values())),allowed=allowed,close=close,support=n,count=count,distance=distance)
    record('protocol',dict(primary='licensed',methods=list(pred),coverage=int(allowed.sum()),near=int(close.sum())))
test()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
