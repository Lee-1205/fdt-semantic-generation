"""V1590. Frozen prototypes on English noun alternatives and development stream. No labels."""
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
    sample=watch.check()
    assert sample['peak_private']<1500*2**20 and sample['ram']>=10*2**30
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>102*2**30+512*2**20+36*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==390 and plan['solve_cap']==0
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
def pack_numeric(name,**kw):
    guard()
    # Upper bound on the uncompressed size plus header per attribute before writing.
    assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file()) + sum(v.nbytes+2048 for v in kw.values()) + 2**18 < plan['output_mib']*2**20
    with (root/(name+'.npz')).open('xb')as f:np.savez_compressed(f,**kw)
save=pack_numeric

from calibrate_ed_v1576 import candidates
from read_ed_v1102 import unit
from separate_ed_v1585 import surround,project
from signed_ed_v1107 import signed,neighbours
from alternate_ed_v1574 import read_roles
from morph_ed_v1094 import TARGET
METHODS=['frequency','kc','pooled','sides','neighbor','rotated','wrong','neighbor_only']
def run():
    bank=dict(load(1571,'bank'));model=dict(load(1585,'metric'))
    pr=dict(load(1589,'prototype'));B=load(1113,'bank')['B']
    def choice(x,r,g,donor):
        assert np.array_equal(g,g[donor])
        o=bank['o'];i,j=candidates(g,o)
        scores=np.empty((len(i),8),'f')
        for k in range(0,len(i),4096):
            tick()
            sl=slice(k,k+4096);u=i[sl];v=j[sl]
            ctx=r[u]
            val=project(x[u],ctx,model)
            def dot(name,A):
                a=unit(A-pr[name+'_center'])
                a[~A.any(1)]=0
                return np.einsum('ij,ij->i',a,pr[name][v])
            raw=dot('neighbor',ctx);base=.5*np.log1p(bank['mass'][v])
            scores[sl]=np.column_stack((base,base+6*dot('kc',x[u,201:297]),
                base+6*dot('pooled',unit(ctx[:,:96]+ctx[:,96:])),base+6*dot('sides',val['sides']),
                base+6*raw,base+6*dot('neighbor',r[donor[u]]),base+6*dot('wrong',val['wrong']),raw))
        assert np.isfinite(scores).all()
        def pick(sel):
            z=np.full((len(g),8),-1,'i')
            for col,v in enumerate(scores.T):
                tick();mx=np.full(len(g),-np.inf,'f')
                np.maximum.at(mx,i[sel],v[sel])
                a=np.flatnonzero(sel&(v==mx[i]))
                if len(a):
                    t=a[np.r_[True,np.diff(i[a])!=0]]
                    z[i[t],col]=j[t]
            assert np.array_equal(z[:,5],z[donor,4])
            return z
        return dict(full=pick(np.ones(len(j),bool)),alternative=pick(bank['valid'][j]))
    addr=load(1574,'natural')
    z=load(1100,'dev');z={k:z[k]for k in ('p','pw')}
    o=load(1355,'boundaries')['o'];V=surround(z,o,np.arange(o[-1]),B,guard)
    X=load(1107,'dev')['X']
    pred=choice(X,V,addr['group'],addr['donor'])
    save('natural',group=addr['group'],donor=addr['donor'],**pred)
    del X,V,z
    z=dict(load(1573,'states'));panel=dict(load(1573,'panel'))
    negvec=load(1528,'vectors')['prior'][read(1096,'roots').index('not')]
    tags=read(1094,'grammar')['tags']
    packet,objects,sites=read_roles(panel,read(1144,'classes'),z,tags,negvec,tick)
    x=load(1573,'features')['X'][objects]
    z['mark']=np.array([1+TARGET.index(tags[j]) if tags[j] in TARGET else 0 for j in z['g']])
    w,f=signed(z,z['o'],neighbours(z['mark'],z['o']),objects,load(1113,'bank')['B'])
    x=np.column_stack([x,w,unit(x[:,105:201]*w),f])
    addr=load(1574,'inspect');g=addr['group']
    r=surround(z,z['o'],objects,B,guard)
    pick=choice(x,r,g,addr['donor'])
    save('inspect',sites=sites,group=g,**pick)
    def emit_object(j):
        v=bank['out'][j].copy()
        v[j<0]=0
        return v
    orig=packet['roles'][:,6].copy()
    variants=['original'];choices=[orig];valid=[packet['valid']]
    for k in ('full','alternative'):
        for c,method in enumerate(METHODS):
            y=emit_object(pick[k][:,c])
            choices.append(y);valid.append(packet['valid'] & y.any(1));variants.append(k+'_'+method)
    i,j=np.nonzero((g[:,None]==g)&(g[:,None]>=0))
    assert np.allclose(x[i,9:201],x[j,9:201])
    counter=x[i].copy();counter[:,201:]=x[j,201:]
    cf=choice(counter,r[j],g[i],np.arange(len(i)))['alternative'][:,4]
    assert np.array_equal(cf,pick['alternative'][j,4])
    save('exchange',recipient=i,donor=j,out=cf)
    data={k:np.concatenate([v]*len(choices)+[v[i]],axis=0)for k,v in packet.items()}
    exchanged=emit_object(cf)
    data['roles'][:,6]=np.concatenate(choices+[exchanged])
    data['valid']=np.concatenate(valid+[packet['valid'][i]&exchanged.any(1)])
    assert all(np.isfinite(a).all()for a in data.values())
    save('packet',**data)
    record('protocol',dict(methods=METHODS,variants=variants,n=len(g),donors=len(i),
      primary='neighbor vs kc, pooled, mixed frequency and rotated. Hold all role slots except the object fixed.'))
run()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
