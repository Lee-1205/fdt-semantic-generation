"""V1794. Estimate predicate readings and emit alternate verbs with label-free argument exchanges"""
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
    assert free>82*2**30+512*2**20+9*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==300 and plan['solve_cap']==0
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
from collections import defaultdict
from components_ed_v1096 import unit
D=dict(load(1790,'prior'));pairs=load(1791,'observed')['pairs']
a=load(1528,'vectors');H=np.zeros((len(a['membership']),1024),'f')
H[np.arange(len(H))[:,None],a['membership']]=a['weight']
H=unit(H)
lookup=defaultdict(list);shared=defaultdict(list)
for i,(v,t) in enumerate(pairs):lookup[v].append(i);shared[t].append(i)
good=D['good'];src=D['src'][good];obj=D['obj'][good]
peer=np.arange(len(src))^1
assert np.array_equal(good[peer],good^1)and np.array_equal(src,src[peer])
def expand(xs):
    count=np.array(list(map(len,xs)));assert count.min()>0
    return np.concatenate(xs),np.repeat(np.arange(len(xs)),count),count.cumsum()-count
entry,row,first=expand([lookup[v]for v in src])
sense=pairs[entry,1]
def fold(x,r,b):
    y=x-(np.add.reduceat(x,b)/np.diff(np.r_[b,len(x)]))[r]
    return y/np.sqrt((np.add.reduceat(y**2,b)/np.diff(np.r_[b,len(x)]))[r]+1.e-7)
def arg(x,r,b):
    highest=np.maximum.reduceat(x,b)
    return np.minimum.reduceat(np.where(x==highest[r],np.arange(len(x)),len(x)),b)
def remap(name):
    z=D[name]
    score=z-np.maximum.reduceat(z,D['first'])[D['row']]
    R=dict(zip(zip(D['row'],D['h']),score))
    return np.array([R.get((k,t),-4.)for k,t in zip(row,sense)])
def family(ctrl):
    vectors=dict(load(1793,'random')if ctrl else load(1792,'trained'))
    old=vectors['group'];new=vectors['split'];mask=vectors['active']
    V=H[np.random.default_rng(1792).permutation(len(H))] if ctrl else H
    Z=unit(V[obj]-vectors['mu'])
    j=np.searchsorted(vectors['ids'],sense)
    assert np.array_equal(vectors['ids'][j],sense)
    seed=vectors['prior'][j]
    out=[];available=[]
    for k,v in enumerate(src):
        avail=[i for i in lookup[v] for q in shared[pairs[i,1]] if pairs[q,0]!=v and mask[pairs[q,0]]]
        alts=[q for i in lookup[v]for q in shared[pairs[i,1]] if pairs[q,0]!=v and mask[pairs[q,0]]]
        out.append(alts);available.extend(avail)
    alt,owner,ptr=expand(out)
    words=pairs[alt,0];assert np.all(src[owner]!=words)
    pos=np.searchsorted(entry+row*len(pairs),np.asarray(available)+owner*len(pairs))
    assert np.array_equal(sense[pos],pairs[alt,1])and np.array_equal(row[pos],owner)
    def sim(emb,sel,Q,k):
        result=[]
        for i in range(0,len(sel),1024):
            tick();z=slice(i,i+1024)
            result.append(np.einsum('ij,ij->i',emb[sel[z]].astype('f'),Q[k[z]]))
        return np.concatenate(result)
    def methods(Q):
        rho=sim(seed,np.arange(len(entry)),Q,row)
        bridge=sim(new,entry,Q,row)
        flat=sim(old,words,Q,owner);specific=sim(new,alt,Q,owner)
        # First score each reading independently of its number of lexicalizations.
        l=fold(rho,row,first);b=fold(bridge,row,first)
        e=fold(specific,owner,ptr);f=fold(flat,owner,ptr)
        context=fold(remap('add'),row,first)
        q=l+b
        raw={'gloss':l,'split':b,'role':q,'full':q+context,'previous':context,
            'old':fold(remap('base'),row,first),'flank':fold(remap('repl'),row,first)}
        decisions={name:sense[arg(x,row,first)]for name,x in raw.items()}
        # A synonym can only be chosen among eligible shared senses.
        scores={'global':f,'specific':e,'role':e+q[pos],'full':e+(q+context)[pos],
            'previous':f+context[pos],'direct':f+l[pos]}
        chosen={name:words[arg(x,owner,ptr)]for name,x in scores.items()}
        return decisions,chosen,dict(seed=rho,split=bridge,specific=specific,flat=flat)
    R={};W={}
    for prefix,query in [('',Z),('swap_',Z[peer])]:
        s,u,info=methods(query)
        if not prefix:save('geometry'+str(int(ctrl)),**info,entry=entry,row=row,sense=sense,words=words,owner=owner,pos=pos)
        for dic,part in [(R,s),(W,u)]:
            for k,v in part.items():
                y=np.full(len(D['src']),-1,'i');y[good]=v;dic[prefix+k]=y
    for dic,methods_ in [(R,['gloss','split','role']),(W,['global','specific','role','direct'])]:
        for k in methods_:assert np.array_equal(dic[k][good^1],dic['swap_'+k][good])
    save('decisions'+str(int(ctrl)),**R)
    save('words'+str(int(ctrl)),**W)
    return dict(entries=len(entry),alternatives=len(alt),rows=len(src),width=[int(n)for n in (np.diff(np.r_[ptr,len(alt)]).min(),np.diff(np.r_[ptr,len(alt)]).max())])
record('inventory',dict(trained=family(False),permuted=family(True)))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
