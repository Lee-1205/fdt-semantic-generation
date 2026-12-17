"""V1124. Independent exact event evaluation on both existing English panels. Compare predicted sites and all-site readout, account for missing subjects, vocabulary, length and documents."""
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
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==0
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

from gold_ed_v1114 import extract
v=np.array(read(1114,'vocab'));trainwords=set(v)
tr=load(1114,'train')
triple=set(map(tuple,v[tr['y'][tr['hits'][:,1:]]]))
def form(y):return y if y.dtype.kind=='U'else v[y]
def summarize(y):return dict(slots=y.sum(0).tolist(),all=int(y.all(1).sum()))
measures={};example={}
for panel in ('dev','transfer'):
    guard();dev=panel=='dev'
    words=read(1093,'dev_words')if dev else read(1121,'words')
    docs=read(1093,'dev_docs')if dev else read(1121,'docs')
    h,labels=extract('dev'if dev else 'train',docs,words,guard);Y=np.array(labels)
    if dev:assert np.array_equal(h,load(1114,'dev')['hits'])
    raw=np.array([x.lower()for s in words for x in s]);assert np.array_equal(Y,raw[h[:,1:]])
    o=np.r_[0,np.cumsum(list(map(len,words)))];length=np.diff(o)[h[:,0]]
    z=dict(load(1113,'dev') if dev else load(1121,'held'))
    assert np.array_equal(z['o'],o)
    registered=np.isin(Y,v);novel=np.array([tuple(a)not in triple for a in Y])
    P=z['pw'].max(1)[h[:,1:]]>0
    roles=dict(load(1116 if dev else 1122,'index'))
    if dev:
        one=load(1117,'words');two=load(1120,'conditional');spell=read(1120,'spelled')
        positions=dict(single=v[one['positions']],conditional=v[two['positions']],zeroC=v[load(1123,'dev_control')['zeroC']],spelling=np.array(spell['positions']))
        final=dict(single=v[one['signed']],conditional=v[two['signed']],spelling=np.array(spell['signed']),**{k:v[two[k]]for k in ('zeroP','zeroG','zeroC')})
    else:
        positions={k:form(x) for k,x in load(1123,'positions').items()}
        final={k:form(x) for k,x in load(1123,'signed').items()}
    a=roles['signed']
    for k,x in positions.items():
        assert np.array_equal(x[a[:,1:]],final[k])
    out=dict(gold=len(h),total_sentences=len(docs),events_in=int(len(set(h[:,0]))),max_length=int(length.max()),n_docs=len(set(docs)),unseen_triples=int(novel.sum()),
        all_in_vocab=int(registered.all(1).sum()),all_have_prior=int(P.all(1).sum()),oov_slots=(~registered).sum(0).tolist())
    indexes={}
    out['role']={}
    for k,b in roles.items():
        assert np.all(b[:,1:]>=o[b[:,0],None]) and np.all(b[:,1:]<o[b[:,0]+1,None])
        ids={r[2]:i for i,r in enumerate(b)}
        assert len(ids)==len(b)
        idx=np.array([ids.get(r[2],-1)for r in h]);ix=idx>=0
        good=ix&(b[idx]==h).all(1)
        out['role'][k]=dict(pred=len(b),center=int(ix.sum()),subject=int((ix&(b[idx,1]==h[:,1])).sum()),object=int((ix&(b[idx,3]==h[:,3])).sum()),all=int(good.sum()),
            false_center=len(b)-int(ix.sum()),missed_center=int((~ix).sum()),wrong_args=int((ix&~good).sum()),reversed=int((ix&(b[idx,1]==h[:,3])&(b[idx,3]==h[:,1])).sum()))
        indexes[k]=(idx,good)
    idx,good=indexes['signed'];present=idx>=0
    out['read']={}
    hit={}
    for k,x in positions.items():
        correct=x[h[:,1:]]==Y
        hit[k]=correct.all(1)&good
        out['read'][k]=dict(on_gold_sites=summarize(correct),oov_recovered=(correct&~registered).sum(0).tolist(),
            on_true_roles=summarize(correct[good]),strict=int(hit[k].sum()),
            same_words_wrong_roles=int((~good&present&(final[k][idx]==Y).all(1)).sum()))
    out['ablate']={k:summarize(final[k][idx[good]]==Y[good])for k in ('zeroP','zeroG','zeroC')}
    out['part']={}
    for key,mask in [('short',length<16),('mid',(length>=16)&(length<=32)),('long',length>32),('novel',novel),('unseen_word',~registered.all(1)),('known_words',registered.all(1)),('missing_prior',~P.all(1)),('in_order',(h[:,1]<h[:,2])&(h[:,2]<h[:,3])),('other_order',(h[:,1]>h[:,2])|(h[:,2]>h[:,3]))]:
        out['part'][key]=dict(n=int(mask.sum()),roles=int(good[mask].sum()),**{k:int(m[mask].sum())for k,m in hit.items()})
    out['comparisons']={}
    doc=np.unique(docs,return_inverse=True)[1].reshape(-1)[h[:,0]]
    draw=np.random.default_rng(1124).integers(0,len(set(docs)),(3000,len(set(docs))))
    N=np.bincount(doc,minlength=draw.shape[1])[draw].sum(1)
    def stat(A,B):
        d=A.astype(int)-B.astype(int)
        sums=np.bincount(doc,weights=d,minlength=draw.shape[1])[draw].sum(1)
        return dict(gain=int((d==1).sum()),loss=int((d==-1).sum()),delta_pp=float(d.mean()*100),
            interval_pp=np.quantile(sums*100/np.maximum(1,N),[.025,.975]).tolist())
    for k in ('sym','grammar','no_p','no_c','flip'):
        out['comparisons']['role_vs_'+k]=stat(good,indexes[k][1])
    for k,j in [('conditional','single'),('zeroC','conditional'),('spelling','single')]:
        out['comparisons'][k+'_vs_'+j]=stat(hit[k],hit[j])
    # A mismatch counts as failure even when a repeated spelling masks wrong roles.
    cases={}
    for title,sel in [('rescued',hit['conditional']&~hit['single']),('damaged',hit['single']&~hit['conditional']),
             ('spelling',hit['spelling']&~registered.all(1)),('failed_read',good&~hit['conditional']),('wrong_role',present&~good),('long',hit['conditional']&(length>32))]:
        cases[title]=[dict(sentence=int(h[j,0]),n=int(length[j]),reference=Y[j].tolist(),pred={k:final[k][idx[j]].tolist()for k in ('single','conditional','spelling','zeroC')})for j in np.where(sel)[0][:8]]
    save(panel,h=h,idx=idx,good=good,registered=registered,P=P,novel=novel,**hit)
    example[panel]=cases;measures[panel]=out
record('example',example);record('evaluation',measures)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
