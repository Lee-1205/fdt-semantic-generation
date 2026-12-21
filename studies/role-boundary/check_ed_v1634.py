"""V1634. Test inferred finite slots with independent inflection evidence, no named cases."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from memory_ed_v1605 import Watch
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
    assert sample['peak_private']<1500*2**20 and sample['ram']>=8*2**30
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>82*2**30+512*2**20+9*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==80 and plan['solve_cap']==0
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
from read_ed_v1102 import unit
from alternate_ed_v1574 import read_roles
from separate_ed_v1585 import surround
from aligned_ed_v1599 import aligned_neighbors
from joint_ed_v1612 import joint,nominal_evidence

from paradigm_ed_v1634 import rescue,verbs
def frames(panel,z,cls,tags,P,lex,calendar,markers):
    """Infer the scope and semantic order using the frozen dependency predictions."""
    n=len(z['o'])-1
    roles=np.zeros((n,9,192),'f');detail=np.zeros((n,4,192),'f')
    scope=np.zeros((n,6),'?');style=np.zeros((n,4),'i');valid=np.zeros(n,'?')
    # Reserved grammatical markers. Unknown lexical nouns are not assigned a reading.
    names=['not','do','be','the']+calendar
    flags=['not','do','be','article']+['time']*len(calendar)
    hits=z['P']@P[[lex.index(w)for w in names]].T>.9999
    fn=[flags[i] if k==1 else '' for i,k in zip(hits.argmax(1),hits.sum(1))]
    mask=markers['mask']
    assert np.array_equal(markers['o'],z['o']) and mask.shape==(len(fn),4)
    for j,k in zip(*np.nonzero(mask)):
        fn[j]=('by','was','were','do')[k]
    rel=[cls['rel'][j] for j in panel['F'][:,2:53].argmax(1)]
    pos=[tags[i] for i in panel['g']]
    assert np.array_equal(panel['g'],z['g']) and np.array_equal(panel['o'],z['o'])
    options=dict(load(1631,'options'))
    assert np.array_equal(options['o'],z['o'])
    allowed=nominal_evidence(lex,read(1094,'grammar'))
    known=set(P[j].tobytes() for j,k in enumerate(allowed) if k)
    nom=[v.tobytes() in known for v in options['prior'][:,0]]
    avail=options['prior'].any(-1)
    # The lookup maps a numeric prior to held-out votes only. Never use a
    # training label for the same root. Suppress ambiguous and zero vectors.
    counts=load(1619,'votes')['counts'];ix={}
    for k,q in enumerate(P):
        code=q.tobytes()
        ix[code]=k if code not in ix else -1
    keys=np.array([[ix.get(q.tobytes(),-1) if q.any() else -1 for q in u]for u in options['prior']])
    votes=counts[keys].copy();votes[keys<0]=0
    attest=verbs(read(1094,'grammar'))
    attested=[k>=0 and lex[k] in attest for k in keys[:,0]]
    masks=np.zeros((n,8),'?');edits=np.zeros(n,'i')
    repairs=np.full(len(fn),-1,'i')
    order=[];ends=[0];centers=[];heads=[];sites=np.full((n,7),-1,'i')
    for j,(l,r)in enumerate(zip(z['o'][:-1],z['o'][1:])):
        if j%64==0:tick()
        for col in range(4):
            f,c,d=joint(pos[l:r],rel[l:r],fn[l:r],avail[l:r],options['op'][l:r],nom[l:r],options['strong'][l:r],col&1,col&2)
            masks[j,col]=f is not None
        if f is None:
            for i,col in enumerate([1,2,3,0]):
                f,c,d=rescue(pos[l:r],rel[l:r],fn[l:r],avail[l:r],options['op'][l:r],nom[l:r],
                             options['strong'][l:r],votes[l:r,:,col],attested[l:r])
                masks[j,4+i]=f is not None
        else:masks[j,4:]=True
        edits[j]=d
        for ix,v in c.items():
            repairs[l+ix]=v
            for dest,src in [('P','prior'),('res','residual'),('p','membership'),('pw','weight')]:
                z[dest][l+ix]=options[src][l+ix,v]
        if f is None:
            # Rejected events cannot produce output. Use a one-site sentinel for numeric batching.
            heads.append(l);centers.append(len(order));order.append(l);ends.append(len(order));continue
        q=[l+k for k in f.content()]
        assert len(set(q))==len(q) and min(q)>=l and max(q)<r
        heads.append(l+f.patient);centers.append(len(order)+q.index(heads[-1]))
        order.extend(q);ends.append(len(order))
        style[j]=[0,2 if f.passive else 0,int(f.negative),int(f.plural)]
        scope[j,:3]=[True,f.determiner>=0,f.modifier>=0]
        for k,x in enumerate((f.actor,f.predicate,f.patient,f.determiner,f.number,f.modifier,f.time)):
            if x>=0:sites[j,k]=l+x
        for dst,x in [(3,f.actor),(5,f.predicate),(6,f.patient),(7,f.determiner),(8,f.time)]:
            if x>=0:roles[j,dst]=z['res'][l+x]
        if f.modifier>=0:detail[j,0]=z['res'][l+f.modifier]
        valid[j]=z['res'][q].any(1).all()
    num=np.zeros((n,192),'f');c=sites[:,4]>=0
    num[c]=z['res'][sites[c,4]]
    out=dict(roles=roles,detail=detail,scope=scope,names=np.zeros((n,9),'?'),style=style,
        valid=valid,number=num,required=sites[:,[4,6]]>=0)
    aligned=surround({k:z[k][order]for k in ('p','pw')},np.asarray(ends),np.asarray(centers),B,guard)
    return out,np.asarray(heads),aligned,sites,masks,edits,repairs

def score(P,vectors):
    q=bank['o']
    keys,inv=np.unique(P,axis=0,return_inverse=True)
    tick();dot=keys@bank['key'].T
    g=np.where((dot>.9999).sum(1)==1,dot.argmax(1),-1)[inv.ravel()]
    chosen=np.full((len(g),2,len(vectors)+1),-1,'i')
    for i,group in enumerate(g):
        if not i%64:tick()
        if group<0:continue
        cand=np.arange(q[group],q[group+1])
        freq=.5*np.log1p(bank['mass'][cand])
        Z=np.stack([R[i]for R in vectors])
        a=unit(Z-pr['neighbor_center']);a[~Z.any(1)]=0
        vals=np.column_stack((freq,freq[:,None]+6*pr['neighbor'][cand]@a.T))
        assert np.isfinite(vals).all()
        for k,ok in enumerate([np.ones(len(cand),bool),bank['valid'][cand]]):
            if ok.any():chosen[i,k]=cand[ok][vals[ok].argmax(0)]
    return g,chosen

def run():
    z=dict(load(1631,'states'));panel=dict(load(1631,'panel'))
    markers=dict(load(1631,'function'));blank=dict(markers,mask=markers['mask'].copy())
    blank['mask'][:,0]=False
    pack,obj,aligned,sites,masks,edits,repairs=frames(panel,z,cls,tags,P,lex,calendar,markers)
    placebo,*_=frames(panel,dict(load(1631,"states")),cls,tags,P,lex,calendar,blank)
    assert not np.any(placebo['valid']&(placebo['style'][:,1]==2))
    assert not np.any(placebo['valid']&~pack['valid'])
    raw=surround(z,z['o'],obj,B,guard)
    group,pred=score(z['P'][obj],[raw,aligned])
    # Isolate the contribution of predicate and noun modifier, independent
    # of voice, subject identity, time, number, negation and article.
    seq=[];ends=[0];center=[]
    for j,(a,v,p,d,q,m,h) in enumerate(sites):
        seq.extend([k for k in (v,m) if k>=0])
        center.append(len(seq));seq.append(obj[j]);ends.append(len(seq))
    core=surround({k:z[k][seq] for k in ('p','pw')},np.asarray(ends),np.asarray(center),B,guard)
    group2,pred2=score(z['P'][obj],[core])
    assert np.array_equal(group,group2) and np.array_equal(pred[:,:,0],pred2[:,:,0])
    pred=np.concatenate([pred,pred2[:,:,1:]],axis=2)
    pred[~pack['valid']]=-1
    pred[sites[:,3]<0]=-1
    alt=bank['out'][pred[:,1]].copy()
    alt[pred[:,1]<0]=0
    assert np.isfinite(alt).all() and np.isfinite(aligned).all()
    save('new',**pack,alternatives=alt)
    save('new_audit',sites=sites,masks=masks,edits=edits,repairs=repairs,group=group,pred=pred,raw=raw,aligned=aligned,core=core,no_by=placebo['valid'])
    return dict(rows=len(group),renderable=int(pack['valid'].sum()),mapped=int((group>=0).sum()))
B=load(1113,'bank')['B'];bank=dict(load(1571,'bank'));pr=load(1589,'prototype')
pr={k:pr[k]for k in ('neighbor','neighbor_center')}
cls=read(1144,'classes');tags=read(1094,'grammar')['tags']
P=load(1528,'vectors')['prior'];lex=read(1096,'roots');calendar=read(1477,'temporal')
record('protocol',dict(new=run(),readers=['frequency','local','aligned','core'],numerical_only=True))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
