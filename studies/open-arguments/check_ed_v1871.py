"""V1871. Fixed event pipeline, vary only additional missing-word evidence and verify stable representation"""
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
    assert free>82*2**30+512*2**20+92*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==600 and plan['solve_cap']==0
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
from constraints_ed_v1846 import attempt
from argument_ed_v1838 import resolve
from finite_ed_v1810 import recover as prior_recover
from evidence_ed_v1817 import recover,unchanged_past
same_past=unchanged_past(read(1094,"grammar"))
from invariant_ed_v1797 import same_form
unchanged=same_form(read(1094,'grammar'))
from read_ed_v1102 import unit
from alternate_ed_v1574 import read_roles
from separate_ed_v1585 import surround
from aligned_ed_v1599 import aligned_neighbors
from joint_ed_v1612 import nominal_evidence
from modifier_ed_v1690 import joint,permits
from auxiliary_ed_v1699 import repair

from paradigm_ed_v1634 import rescue,verbs
def frames(panel,z,cls,tags,P,lex,calendar,markers,do_repair):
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
    options=dict(load(input_id,'options'))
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
    fixed=[k>=0 and lex[k]in unchanged for k in keys[:,0]]
    corroborated=[k>=0 and (lex[k] in same_past or lex[k] in attest) for k in keys[:,0]]
    eligible=morph['eligible']
    proposed=eligible&form.any(1)&~avail.any(1)&(~z['res'].any(1))
    proper=panel['F'][:,53+cls['pos'].index('PROPN')].astype('f')
    cand=proposed&((proper>.5)|np.array([p in ('NNP','NNPS')for p in pos]))
    # Corroboration by one neighbouring prior or near agreement of syntactic and usage evidence.
    # The cutoffs are tuned on the observed diagnostic. Unseen trials follow.
    contextual=(evidence[:,3]>=.5)|((evidence[:,1]>=.45)&(evidence[:,0]>=.25))
    cand|=proposed&contextual&np.array([p=='PRP' and k=='nsubj'for p,k in zip(pos,rel)])
    # Require support in at least one of the independent usage views.
    backed=(evidence[:,3]>=.50)|(evidence[:,4]>=.40)|(evidence[:,2]>=.45)
    possible=proposed & (cand|contextual|backed)
    route=np.zeros(n,'i')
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
        # Active singular name and unchanged past under an overt determiner.
        off=r-l-int(fn[r-1]=='time')
        if (f is None and off>=4 and fn[l:l+3]==['','','article'] and
                pos[l]=='NNP' and rel[l]=='nsubj' and pos[l+1] in ('VB','VBP','VBN')
                and rel[l+1]=='root' and keys[l+1,0]>=0 and lex[keys[l+1,0]] in unchanged):
            t=pos[l:r].copy();t[1]='VBD'
            f,c,d=joint(t,rel[l:r],fn[l:r],avail[l:r],options['op'][l:r],nom[l:r],options['strong'][l:r],True,True,allow[l:r])
            if f is not None:
                assert f.predicate==1 and not f.passive
                c[1]=0;d+=1
        if f is None:
            f,c,d,prior=prior_recover(pos[l:r],rel[l:r],fn[l:r],avail[l:r],options['op'][l:r],nom[l:r],
                options['strong'][l:r],allow[l:r],attested[l:r],fixed[l:r])
        if f is None and do_repair:
            f,c,d,route[j]=recover(pos[l:r],rel[l:r],fn[l:r],avail[l:r],options['op'][l:r],nom[l:r],
                options['strong'][l:r],allow[l:r],corroborated[l:r],fixed[l:r])
        # A proper subject may have no base lexical reading.
        # Permit the nominal test only within a separately verified subject site.
        if (f is None and cand[l] and pos[l]=='NNP' and rel[l]=='nsubj'):
            m=nom[l:r].copy();m[0]=True
            v=avail[l:r].copy();v[0,0]=True
            f,c,d,route[j]=recover(pos[l:r],rel[l:r],fn[l:r],v,options['op'][l:r],m,
                options['strong'][l:r],allow[l:r],corroborated[l:r],fixed[l:r])
            if f is not None:assert f.actor==0
        if f is None:
            f,c,d,route[j]=resolve(pos[l:r],rel[l:r],fn[l:r],avail[l:r],options['op'][l:r],nom[l:r],
                options['strong'][l:r],allow[l:r],fixed[l:r],proposed[l:r],contextual[l:r])
            if f is not None:cand[l+f.actor]=True
        if f is None or (f.determiner<0 and proposed[l+f.patient]):
            override,choices,added,reason=attempt(pos[l:r],rel[l:r],fn[l:r],options['op'][l:r],
                avail[l:r],possible[l:r],grammatical[l:r],morph['tense'][l:r])
            if override is not None:
                f,c,d,route[j]=override,choices,added,reason
        # Cross-check a conflicting parse. Only a single finite past, object
        # and determiner can follow this unknown, without extra subordinators.
        if (f is None and off in (4,5) and possible[l] and fn[l:l+3]==['','','article']
              and pos[l+1] in ('VBN','VBD') and rel[l+1] in ('root','advcl','xcomp')
              and rel[l+2]=='det' and rel[l+off-1]=='obj'
              and grammatical[l+1,1] and morph['tense'][l+1,0]
              and options['strong'][l+1,1] and not options['op'][l:l+3].any()
              and (off==4 or options['op'][l+3,5])):
            p=pos[l:r].copy();s=rel[l:r].copy()
            p[0:2]=['NNP','VBD'];s[0:2]=['nsubj','root']
            f,c,d=joint(p,s,fn[l:r],avail[l:r],options['op'][l:r],nom[l:r],options['strong'][l:r],True,True,allow[l:r])
            if f is not None:
                assert f.actor==0 and f.predicate==1 and f.patient==off-1 and not f.negative and not f.passive
                c[1]=1;route[j]=9
                if off==5:c[off-1]=2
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
        a,b=l+f.actor,l+f.patient
        if not eligible[a]:valid[j]=False;continue
        open_a=bool(possible[a])
        open_b=bool(possible[b] and route[j]==7 and f.determiner<0 and not f.plural)
        if open_a:roles[j,3]=form[a]
        if open_b:roles[j,6]=form[b]
        valid[j]=all(z['res'][t].any() or (t==a and open_a) or (t==b and open_b) for t in q)
    num=np.zeros((n,192),'f');c=sites[:,4]>=0
    num[c]=z['res'][sites[c,4]]
    out=dict(roles=roles,detail=detail,scope=scope,names=np.zeros((n,9),'?'),style=style,
        valid=valid,number=num,required=sites[:,[4,6]]>=0)
    out["names"][:,3]=(sites[:,0]>=0)&possible[sites[:,0]]&valid
    out["names"][:,6]=(route==7)&valid
    aligned=surround({k:z[k][order]for k in ('p','pw')},np.asarray(ends),np.asarray(centers),B,guard)
    return out,sites,repairs,route

B=load(1113,'bank')['B']
cls=read(1144,'classes');tags=read(1094,'grammar')['tags']
P=load(1528,'vectors')['prior'];lex=read(1096,'roots');calendar=read(1477,'temporal')
for src,input_id,form_id,vote_id,morph_id in [[1813,1814,1870,1837,1864],[1827,1824,1870,1837,1864],[1842,1843,1870,1843,1864],[1853,1854,1870,1854,1864],[1860,1861,1870,1861,1864]]:
    z=dict(load(input_id,'states'));panel=dict(load(input_id,'panel'));markers=dict(load(input_id,'function'))
    h=dict(load(form_id,'words'+str(src)))
    assert np.array_equal(z['o'],h['o'])
    form=h['form']
    evidence=load(vote_id,'scores'+str(src))['vote']
    morph=dict(load(morph_id,'morph'+str(src)))
    full=evidence.copy()
    controls=[]
    for arm in ('all','syntax','none'):
        tick()
        evidence=full.copy()
        if arm=='syntax':
            evidence[:,0]=full[:,1];evidence[:,2:]=0
        if arm=='none':evidence[:]=0
        result,_,_,_=frames(panel,{k:v.copy()for k,v in z.items()},cls,tags,P,lex,calendar,markers,True)
        controls.append(result['valid'])
    save('available'+str(src),masks=np.stack(controls))
    evidence=full
    pack,sites,repairs,route=frames(panel,z,cls,tags,P,lex,calendar,markers,True)
    save('packet'+str(src),**pack)
    save('inspect'+str(src),sites=sites,repairs=repairs,route=route)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
