"""V1455. Unify operator binding across nominal edges and copular edges."""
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
    assert free>105*2**30+33*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==35 and plan['solve_cap']==0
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
from grammar_ed_v1187 import encode
from event_ed_v1115 import states
from clause_ed_v1421 import design
from scope_ed_v1415 import build
from residual_ed_v1165 import project
from morph_ed_v1094 import propose
from collections import Counter
infer=build(load,read,guard,tick)
g=read(1094,'grammar');index={w:i for i,w in enumerate(read(1096,'roots'))}
with load(1096,'model')as f:bank={k:f[k] for k in ('D','soft','counts','lex')}
load_neg=load(1408,'axis')['P'][0]
coef=load(1421,'link')['coef'];codes=dict(load(1165,'codes'))
def packet(name,src,enc,main):
    dest={1425:'control',1435:'transfer1',1444:'probe'}.get(enc,name)
    u=dict(load(enc,name+'_trusted_audit'));a=u if enc==main else dict(load(main,name+'_audit'))
    z=dict(load(main,name+'_semantic'));o=load(enc,name+'_routing')['o']
    base,obs=infer(src,a,z,u,o)
    if name=='probe':
        save(dest+'_simple',**base)
    t={k:v.copy() for k,v in base.items()}
    tags=np.asarray(g['tags'])[u['tags']]
    rel=np.asarray(read(1144,'classes')['rel'])[u['rel']]
    words=[s.lower()for row in src for s in row]
    def vec(k,tag=None):
        w=propose(words[k],tag or tags[k],g)
        if w not in index:return np.zeros(192,'f')
        j=index[w]
        return project(codes['address'][[j]],codes['mass'][[j]],bank['D'],guard)[0]
    tick(2)
    U=states(encode(src,g,bank,index,guard,u['tags']),bank['D'],guard)
    ix,F=design(U,g['tags'],guard)
    scores=F@coef
    def score(drop):
        alt=F.copy();alt[:,drop]=0
        return alt@coef
    tick(3)
    logits=np.stack([scores,score(slice(1,385)),score(slice(385,577))],1)
    assert np.isfinite(logits).all()
    sites={k:r for r,k in enumerate(ix)}
    h=obs['h'];m=len(h);sender=np.zeros((m,3,241),'f')
    selected=np.zeros((m,3),bool);rows=np.full((m,3),-1,'i')
    operator=np.zeros((m,2,241),'f')
    bridge=[];join=[];cut=[];moved=[];modal=np.zeros((m,192),'f')
    # A directed dependency to an embedded predicate is a potential barrier
    # to attaching a token after the marker to an earlier noun.
    head=np.repeat(u['o'][:-1],np.diff(u['o']))+u['parent']
    basis=load(1438,'marks')['P']
    membership=(U['P']@basis.T).max(1)
    # A local agreement constraint over two distinct finite predicates.
    # A predicted parent cannot take its child's object or its own complementizer or embedded predicate.
    # Require a pair of finite auxiliaries, a marker and two distinct nominatives.
    # No edits outside the source sentence or across time edges.
    transferred=np.zeros(len(z['kind']),bool)
    strong={};retired=np.zeros(m,bool);replacement=np.zeros((m,192),'f')
    pred={}
    for j,(_,l,v,r)in enumerate(h):pred.setdefault(v,[]).append(j)
    for j,(_,old,v,r)in enumerate(h):
        if j%128==0:guard()
        lo,hi=o[U['s'][v]:U['s'][v]+2]
        if not (lo<=old<v<r<hi and rel[r]=='obj' and head[r]==v and tags[v]=='VB'):continue
        if len(pred[v])!=1 or t['kind'][j]not in (0,5):continue
        subs=[x for x in range(max(lo,v-5),v)if rel[x]=='nsubj' and head[x]==v and x+1<v
              and rel[x+1]=='aux' and head[x+1]==v and tags[x+1]=='MD']
        if len(subs)!=1:continue
        l=subs[0];k=l-1;p=k-1
        if p<lo+2 or tags[p]!='VB' or head[v]!=p or rel[v] not in ('ccomp','root'):continue
        u0=p-1
        if words[u0] in ('not',"n't") and head[u0]==p and rel[u0]=='advmod':u0-=1
        s=u0-1
        clash=head[u0]==v and tags[u0]=='MD' and head[s]==p and rel[v]=='ccomp' and rel[p]=='root' and head[k]==v
        if not (s==lo and rel[s]=='nsubj' and head[s] in (p,v) and rel[u0]=='aux' and (head[u0]==p or clash)
                and tags[u0] in ('VBD','VBZ','VBP','MD') and old in (s,l)):continue
        if tags[u0]!='MD' and propose(words[u0],tags[u0],g)!='do':continue
        if any(not tags[i] in ('NN','NNP','NNS','NNPS','PRP')for i in (s,l)):continue
        if sum(rel[lo:hi]=='nsubj')!=2 or np.any((rel[lo:hi]=='obj')&(head[lo:hi]==p)):continue
        # A train-supported membership or a high learned gate needs a syntactic witness.
        supported=membership[k]>.999
        learned=k in sites and scores[sites[k]]>0
        marker=rel[k]in ('mark','advmod')and head[k]==v
        if not (marker and (learned or supported) or supported and tags[k]=='DT' and rel[k]=='det'):continue
        other=pred.get(p,[])
        if len(other)>1 or other and (h[other[0],1]!=s or h[other[0],3]not in (k,v,r)):continue
        if any(not vec(index_).any() for index_ in (l,s,p,k,u0)):continue
        if clash:
            b,e=z['offset'][j:j+2]
            if np.any(z['kind'][b:e]==20):continue
            transferred[b+3:e]|=(a['site'][b+3:e]==u0)&(z['kind'][b+3:e]==13)
            t['suppress'][b+3:e]|=transferred[b+3:e]
        strong[j]=(s,p,k,supported)
        if l!=old:
            replacement[j]=vec(l)
            t['actor'][j]=replacement[j]
            h[j,1]=l
        # If the marker was assigned to the subject as a determiner, move it as a link.
        b,e=z['offset'][j:j+2]
        t['suppress'][b+3:e]|=(a['site'][b+3:e]==k)
        if other:retired[other[0]]=True
    for j,(seg,l,v,r)in enumerate(h):
        if j%128==0:guard()
        b,e=z['offset'][j:j+2];at=a['site'][b:e]
        lo,hi=o[U['s'][v]:U['s'][v]+2]
        if not lo<=l<v<r<hi:continue
        if r+2<hi and tags[r+1]=='WRB' and rel[r+1]=='advmod' and r+1<head[r+1]<hi:
            for d in range(b+3,e):
                if a['site'][d]==head[r+1] and z['kind'][d] in (24,28) and not z['neg'][d]:
                    t['suppress'][d]=True;cut.append([j,d])
        kind=t['kind'][j]
        k=l-(3 if kind==3 else 1)
        if k<lo:continue
        if kind in (3,5):
            # Surface modifiers from before the complement marker are not child modifiers.
            for d in range(b+3,e):
                if a['site'][d]<k and z['kind'][d]==15 and not z['neg'][d]:
                    t['suppress'][d]=True;moved.append([j,d])
            if v==l+2 and tags[l+1]=='MD' and rel[l+1]=='aux' and l+1 not in at and 13 not in z['kind'][b:e]:
                modal[j]=vec(l+1)
        # Link two complete events on either side of a wh-clause boundary.
        if j and tags[k]=='WRB' and rel[k]=='advmod' and head[k]==v and kind==0:
            prev=h[j-1]
            if prev[3]+1==k and prev[1]>=lo and prev[2]<prev[3] and vec(k).any():
                bridge.append([j-1,j]);join.append(vec(k))
                t['suppress'][b+3:e]|=(at[3:]==k)
                continue
        if (k not in sites and j not in strong) or k<lo+2 or kind not in (0,3,5):continue
        p=k-1;s=p-1
        # A base verb licensed by a finite auxiliary carries the same predicate role.
        # Only accept an affix or negator attached to this governor inside this sentence.
        aux=neg=-1
        if tags[p]=='VB':
            if words[s] in ('not',"n't") and rel[s]=='advmod' and head[s]==p:
                neg=s;s-=1
            if s<=lo or tags[s] not in ('VBD','VBP','VBZ','MD') or rel[s]!='aux' or (head[s]!=p and j not in strong):continue
            if tags[s]!='MD' and propose(words[s],tags[s],g)!='do':continue
            aux=s;s-=1
        elif tags[p]not in ('VBD','VBZ','VBP'):continue
        if tags[s]not in ('PRP','NNP','NNPS','NN','NNS'):continue
        if rel[s]!='nsubj' or (j not in strong and rel[k] not in ('mark','advmod')and kind!=3):continue
        if head[s]!=p and j not in strong:
            # Reassign a duplicate nsubj only if there are exactly two competing
            # subjects for a single embedded predicate, and no subject for its
            # immediate finite governor. Never reach across a sentence boundary.
            if not (head[s]==head[l]==v and rel[l]=='nsubj' and rel[v]=='ccomp'
                    and head[v]==p and head[k]==v and rel[p]=='root'
                    and aux>=0 and lo==s and s<aux<p<k<l<v<hi):continue
            subjects=(rel[lo:hi]=='nsubj')
            if np.sum(subjects&(head[lo:hi]==v))!=2 or np.any(subjects&(head[lo:hi]==p)):continue
        if p in h[:,2] and j not in strong:continue
        # No certificate for the parent if an auxiliary or negator would be lost.
        if s>lo and tags[s-1] not in (',',':','CC','-LRB-','.'):continue
        blocks=np.stack([vec(s),vec(p),vec(k)])
        if not blocks.any(1).all():continue
        if aux>=0:
            form=vec(aux)
            if not form.any():continue
            operator[j,0,:192]=form
            operator[j,0,192+int(u['tags'][aux])]=1
            if neg>=0:
                operator[j,1,:192]=load_neg
                operator[j,1,192+g['tags'].index('RB')]=1
        rows[j]=[s,p,k]
        sender[j,:,:192]=blocks
        sender[j,np.arange(3),192+u['tags'][[s,p,k]].astype('i')]=1
        if k in sites:selected[j]=logits[sites[k]]>0
        if j in strong:
            assert strong[j][:3]==(s,p,k)
            selected[j,0]=True
            if strong[j][3]:selected[j,2]=True
    # Reject a determiner as an embedded subject. Preserve finite subjects,
    # including pleonastics, until separately audited as semantic roles.
    extra_attr=np.zeros((m,241),'f');cop=np.zeros(m,bool)
    short=np.zeros(m,bool);candidate_upgrade=np.zeros(m,bool)
    for i,(_,l,v,r)in enumerate(h):
        if i%128==0:guard()
        if retired[i] or not (0<=l<v<r<len(head)):continue
        if selected[i,0]:
            if rel[l]=='det' and head[l]==v:
                selected[i]=False
                rows[i]=-1
            continue
        lo,hi=o[U['s'][v]:U['s'][v]+2]
        if not (lo<=l and r<hi and rel[l]=='nsubj' and head[l]==v and rel[v] in ('ccomp','root')):continue
        p=head[v];k=p+1
        if not (lo<p<k<l and rel[k]=='mark' and head[k]==v and membership[k]>.999):continue
        if not all(head[x]==l and rel[x] in ('det','compound','amod','nummod','nmod:poss')
                   for x in range(k+1,l)):continue
        if p in pred or rel[p] not in ('root','ccomp','conj'):continue
        if any(k==v0[2]for v0 in rows[selected[:,0]]):continue
        if t['kind'][i] not in (0,5):continue
        # The parent packet must cover every token between its subject and its predicate.
        dep=[x for x in range(max(lo,p-5),p) if head[x]==p and rel[x]=='nsubj']
        if len(dep)!=1:continue
        s=dep[0]
        if s>lo and tags[s-1] not in (',',':','CC','-LRB-','.'):continue
        if tags[s] not in ('PRP','NNP','NNS','NN'):continue
        # Attach operators to either type of predicate; the left edge of a
        # multi-word subject may be several modifiers away from its head.
        if rel[v]=='root' and not (head[p]<lo and rel[p]=='root' and head[k]==v and
                np.any((head[l+1:v]==v)&(rel[l+1:v]=='aux'))):continue
        is_adj=tags[p]=='JJ'
        has_aux=(tags[p]in ('VB','VBP') and p-s in (2,3) and rel[s+1]=='aux' and head[s+1]==p
                 and (tags[s+1]=='MD' or propose(words[s+1],tags[s+1],g)=='do')
                 and (p==s+2 or (words[p-1] in ('not',"n't") and rel[p-1]=='advmod' and head[p-1]==p)))
        if is_adj:
            if p-s not in (2,3) or rel[s+1]!='cop' or head[s+1]!=p:continue
            if p-s==3 and not (tags[p-1]=='RB' and rel[p-1]=='advmod' and head[p-1]==p):continue
            form=words[s+1].replace(chr(8217),"'")
            contracted=form in ("'m","'re","'s")
            if not contracted and propose(form,tags[s+1],g)!='be':continue
            if tags[s+1]not in ('VBZ','VBP','VBD'):continue
        elif has_aux:
            if not vec(s+1).any():continue
        elif not (p==s+1 and tags[p]in ('VBP','VBD','VBZ') and k in sites and scores[sites[k]]>0):
            continue
        blocks=np.stack([vec(s),vec(p),vec(k)])
        if not blocks.any(1).all():continue
        if is_adj:
            if p-s==3:
                adv=vec(p-1)
                if not adv.any():continue
                if words[p-1]in ("not","n't"):operator[i,1,:192]=load_neg
                else:extra_attr[i,:192]=adv
            a0=index['be']
            operator[i,0,:192]=project(codes['address'][[a0]],codes['mass'][[a0]],bank['D'],guard)[0]
            operator[i,0,192+int(u['tags'][s+1])]=1
            cop[i]=True;short[i]=contracted
        elif has_aux:
            operator[i,0,:192]=vec(s+1)
            operator[i,0,192+int(u['tags'][s+1])]=1
            if p-s==3:
                operator[i,1,:192]=load_neg
                operator[i,1,192+g['tags'].index('RB')]=1
        rows[i]=[s,p,k]
        sender[i,:,:192]=blocks
        sender[i,np.arange(3),192+u['tags'][[s,p,k]].astype('i')]=1
        if has_aux:
            sender[i,1,192:]=0
            sender[i,1,192+g['tags'].index('VB')]=1
        selected[i,0]=True
        candidate_upgrade[i]=True
    save(dest+'_predication',cop=cop,short=short,degree=extra_attr)
    assert all(selected[i,0]for i in strong)
    assert not selected[retired,0].any()
    save(dest+'_topology',active=~retired,transferred=transferred)
    tick(2)
    sender[~selected[:,0]]=0
    operator[~selected[:,0]]=0
    extra=dict(matrix=operator,sender=sender,enabled=selected[:,0],modal=modal,
               nodes=np.asarray(bridge,'i').reshape(-1,2),V=np.asarray(join,'f').reshape(-1,192))
    save(dest+'_scope',**t)
    save(dest+'_parent',**extra)
    save(dest+'_inspect',**obs,rows=rows,selected=selected,ix=ix,logits=logits,
         cut=np.asarray(cut,'i').reshape(-1,2),moved=np.asarray(moved,'i').reshape(-1,2))
    return dict(new=int(candidate_upgrade.sum()),copular=int(cop.sum()),transferred=int(transferred.sum()),strong=len(strong),retired=int(retired.sum()),corrected=int(replacement.any(1).sum()),aux=int(operator[:,0].any(1).sum()),negative=int(operator[:,1].any(1).sum()),eligible=int((rows[:,0]>=0).sum()),on=selected.sum(0).tolist(),bridge=len(bridge),
                blocked=len(cut),external=len(moved),modal=int(modal.any(1).sum()),candidates=len(ix))
summary={'probe':packet('probe',read(1451,'source'),1452,1452)}
for n,v,f in [('dev',1093,'dev_words'),('transfer',1121,'words')]:
    summary[n]=packet(n,read(v,f),1397,1403)
record('summary',summary)
import torch
assert not torch.cuda.is_initialized()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
