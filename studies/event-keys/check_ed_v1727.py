"""V1727. Re-read failed subjects and objects with document-only role evidence"""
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
    assert free>82*2**30+512*2**20+82*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==180 and plan['solve_cap']==0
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
from joint_ed_v1612 import nominal_evidence
from modifier_ed_v1690 import joint,permits
from auxiliary_ed_v1699 import repair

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
    options=dict(load(1723,'options'))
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
    may_modify=permits(read(1094,'grammar'),lex)
    allow=[k>=0 and may_modify[k] for k in keys[:,0]]
    votes=counts[keys].copy();votes[keys<0]=0
    attest=verbs(read(1094,'grammar'))
    attested=[k>=0 and lex[k] in attest for k in keys[:,0]]
    grammatical=np.asarray([[k>=0 and lex[k]in attest for k in line]for line in keys])
    masks=np.zeros((n,8),'?');edits=np.zeros(n,'i')
    repairs=np.full(len(fn),-1,'i')
    order=[];ends=[0];centers=[];heads=[];sites=np.full((n,7),-1,'i')
    for j,(l,r)in enumerate(zip(z['o'][:-1],z['o'][1:])):
        if j%64==0:tick()
        for col in range(4):
            f,c,d=joint(pos[l:r],rel[l:r],fn[l:r],avail[l:r],options['op'][l:r],nom[l:r],options['strong'][l:r],col&1,col&2,allow[l:r])
            masks[j,col]=f is not None
        if f is None:
            for i,col in enumerate([1,2,3,0]):
                f,c,d=rescue(pos[l:r],rel[l:r],fn[l:r],avail[l:r],options['op'][l:r],nom[l:r],
                             options['strong'][l:r],votes[l:r,:,col],attested[l:r])
                masks[j,4+i]=f is not None
        else:masks[j,4:]=True
        if f is None:
            f,c,d=repair(pos[l:r],rel[l:r],fn[l:r],avail[l:r],options['op'][l:r],nom[l:r],
                        options['strong'][l:r],allow[l:r],grammatical[l:r])
        # Parser may accept a proper plural with no residual before the alternative is considered.
        if f is not None and f.plural and f.number>=0:
            t=l+f.patient
            if not z['res'][t].any() and avail[t,2] and options['op'][l+f.number,5]:
                c[f.patient]=2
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

B=load(1113,'bank')['B']
cls=read(1144,'classes');tags=read(1094,'grammar')['tags']
P=load(1528,'vectors')['prior'];lex=read(1096,'roots');calendar=read(1477,'temporal')
z=dict(load(1723,'states'));panel=dict(load(1723,'panel'));markers=dict(load(1723,'function'))
pack,obj,aligned,sites,masks,edits,repairs=frames(panel,z,cls,tags,P,lex,calendar,markers)
docs=dict(load(1723,'documents'))
with load(1723,'options')as variants:
    raw=variants['prior'][:,0].copy();op=variants['op']
# Wh interrogatives, one finite auxiliary, one overt subject, optional negation, bare predicate and a time adjunct.
date=P[[lex.index(q)for q in calendar]]
when=(raw@date.T>.9999).sum(1)==1
who,which=(raw@P[[lex.index(q)for q in ['who','which']]].T>.9999).T
def ask(i):
    l,r=z['o'][i:i+2]
    t=np.where(when[l:r])[0]+l
    if len(t)!=1 or t[0] not in (l,r-1):return
    lo=l+int(t[0]==l);hi=r-int(t[0]==r-1)
    if hi-lo<4 or not (who[lo] or which[lo]):return
    d=lo+1+int(which[lo])
    if not markers['mask'][d,3] or markers['mask'][lo:hi].sum()!=1:return
    if hi-d not in (3,4) or op[lo:hi,:3].sum()!=int(op[d+2,3]):return
    negative=int(op[d+2,3])
    if hi!=d+3+negative:return
    coords=raw[[d+1,hi-1,t[0]]]
    if coords.any(1).all():return coords,negative
active=pack['valid']&(sites[:,[0,1,6]]>=0).all(1)
keys=z['P'][sites[:,[0,1,6]]].copy()
keys[~active]=0
from document_roles_ed_v1727 import recover
raw_opts=dict(load(1723,'options'))
Vocab=verbs(read(1094,'grammar'))
known={P[k].tobytes()for k,w in enumerate(lex)if w in Vocab}
verb=np.asarray([[p.tobytes()in known for p in u] for u in raw_opts['prior']])
fix,support=recover(docs,pack,z,keys,active,raw_opts,markers['mask'],op,when,panel,tags,cls,verb,tick)
record('repairs',[[int(d),int(i),*u]for (d,i),u in support.items()])
# Sentence features are shared immutably. Repairs live under a document-specific copy.
old=len(active);K=len(fix)
def expand(X):
    return np.concatenate([X,np.zeros((K,*X.shape[1:]),X.dtype)])
pack={k:expand(v)for k,v in pack.items()}
keys=expand(keys);active=expand(active)
for extra,((d,i),(r,y,n))in enumerate(fix.items()):
    t=old+extra
    section=docs['s'][docs['o'][d]:docs['o'][d+1]]
    section[section==i]=t
    keys[t]=y;active[t]=True;pack['valid'][t]=True
    pack['style'][t,2]=n;pack['scope'][t,0]=True;pack['required'][t,1]=True
    pack['roles'][t,[3,5,6,8]]=r
negative=pack['style'][:,2]
paths=['literal','same','undirected','shuffle','restricted','directed','reverse']
bank=dict(load(1698,'semantic'));tr=dict(load(1698,'transfer'))
def project(X,K,Y):
    ix={x.tobytes():i for i,x in enumerate(K)}
    assert len(ix)==len(K)
    which=np.array([ix.get(x.tobytes(),-1) for x in X])
    out=Y[which].copy()
    out[which<0]=0
    return out
# One common table for queries and memory. No table of answers, query pairs or templates.
V=project(P,bank['key'],bank['direction'])
C=dict(load(1718,'concepts'))
lookup={x.tobytes():slice(*C['o'][i:i+2]) for i,x in enumerate(C['key'])}
def relation(q,x):
    a=lookup.get(q.tobytes());b=lookup.get(x.tobytes())
    if a is None or b is None:return [-1.]*4
    return [float(np.max(C[c][a]@C[d][b].T)) for c,d in [('base','base'),('base','up'),('up','base'),('permuted','permuted')]]
assert np.array_equal(tr['P'],P)
mapping={row.tobytes():i for i,row in enumerate(P)}
addresses=np.array([mapping.get(row.tobytes(),-1) for row in keys[:,1]])
take=np.full((len(paths),len(docs['q'])),-1,'i');counts=np.zeros_like(take)
qgood=np.zeros(take.shape[1],bool)
trace=np.full((take.shape[1],2,5),-2,'f')
cand=np.full((take.shape[1],2),-1,'i')
for b,(d,q) in enumerate(docs['q']):
    if b%32==0:tick()
    query=ask(q)
    if query is None:continue
    qgood[b]=True
    k,n=query
    s=docs['s'][slice(*docs['o'][d:d+2])]
    a,v,t=((keys[s]*k).sum(2)>.9999).T;pol=negative[s]==n
    ok=a&t&pol&active[s]
    ix=np.flatnonzero(ok)
    if not len(ix):continue
    exact=np.flatnonzero(ok&v)
    if len(exact):
        counts[:,b]=len(exact)
        if len(exact)==1:take[:,b]=int(exact[0])
        continue
    # Inconsistent history (the verb is known in this document but no unique event for these fields).
    if (v&active[s]).any():continue
    if len(ix)>2:continue
    ref=addresses[s[ix]];ask_id=mapping.get(k[1].tobytes(),-1)
    if ask_id<0 or np.any(ref<0):continue
    cand[b,:len(ix)]=ix
    sims=np.array([relation(k[1],P[m])+[float(V[ask_id]@V[m])] for m in ref])
    trace[b,:len(ix)]=sims
    eq,broader,narrower,null,token=sims.T
    for h,w in enumerate([eq,np.maximum.reduce([eq,broader,narrower]),null,eq if n else np.maximum(eq,broader),np.maximum(eq,narrower if n else broader)],start=1):
        ix2=np.flatnonzero(w>=.90)
        counts[h,b]=len(ix2)
        if len(ix2)==1:take[h,b]=ix[ix2[0]]
# Fail closed on an opposing record with identical actor/action/day/patient including quantity.
# No original sentence or string ids are read.
blocked=np.zeros_like(take,dtype=bool)
for b,(d,q)in enumerate(docs['q']):
    if b%32==0:tick()
    s=docs['s'][slice(*docs['o'][d:d+2])]
    for i in np.unique(take[1:6,b]):
        if i<0:continue
        row=s[i]
        ix=s[active[s]&(negative[s]!=negative[row])&((keys[s]*keys[row]).sum(2)>.9999).all(1)]
        if not len(ix):continue
        identical=(pack['roles'][ix,6]==pack['roles'][row,6]).all(1)
        identical&=(pack['detail'][ix,0]==pack['detail'][row,0]).all(1)
        identical&=(pack['number'][ix]==pack['number'][row]).all(1)
        identical&=(pack['style'][ix,3]==pack['style'][row,3])
        if identical.any():
            mask=(take[:,b]==i)&(np.arange(len(take))!=0)
            blocked[mask,b]=1;take[mask,b]=-1
# Paired red-team intervention. Flip the query polarity and locate the new role tuple,
# keeping the original question and history otherwise intact.
for b,(d,q)in enumerate(docs['q']):
    if b%32==0:tick()
    take[6,b]=-1
    if take[4,b]<0:continue
    s=docs['s'][slice(*docs['o'][d:d+2])]
    chosen=s[take[4,b]]
    same=((keys[s]*keys[chosen]).sum(2)>.9999).all(1)
    ix=np.flatnonzero(same&(negative[s]!=negative[chosen])&active[s])
    counts[6,b]=len(ix)
    if len(ix)==1:take[6,b]=ix[0]
indices=docs['s'][docs['o'][docs['q'][:,0]][None,:]+np.maximum(0,take)]
x={k:v[indices.ravel()] for k,v in pack.items()}
for k,v in x.items():
    v[take.ravel()<0]=0
    assert np.isfinite(v).all()
assert np.array_equal(x['valid'],take.ravel()>=0)
save('packet',**x)
save('audit',routed=docs['s'],sites=sites,masks=masks,edits=edits,repairs=repairs,active=active,keys=keys,negative=negative,take=take,counts=counts,qgood=qgood,blocked=blocked,cand=cand,trace=trace)
record('protocol',dict(paths=paths,read=int(qgood.sum()),selected=(take>=0).sum(1).tolist(),dtype='numeric event state only'))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
