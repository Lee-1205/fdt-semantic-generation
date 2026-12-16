"""Persistent memory audit. Local derivatives only. Zero model training, no context fed to static views."""
from pathlib import Path
import sys,time,os,csv,shutil,hashlib,re,json,math
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
from ed_memory_v576 import Watch
w=Watch();w.check(True);start=time.monotonic()
P=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(P),str(P/'src')]
import numpy as np
import torch
torch.set_num_threads(2)
from collections import Counter,defaultdict
from data_ed_v779 import tokenizer
from torch.nn import functional as F
tok=tokenizer()
A=P/'research/artifacts';D=P/'runs';G=A/'ed_v170_gum_r218'
O=P.parent/'outputs/FDT_ED_BPE_20261216_evidence'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def guard():
    w.check()
    if time.monotonic()-start>200 or shutil.disk_usage(P).free<105*2**30:raise RuntimeError('audit bound')
def run(v):return D/('ed_v%d_dec16'%v)
def save(p,data):
    with p.open('x')as f:json.dump(data,f,ensure_ascii=True,indent=1)
def load_arr(file):
    p=run(788)/file
    assert sha(p)==summary['outputs'][file]['sha']
    with np.load(p,allow_pickle=False)as z:return {k:z[k]for k in z.files}
assert sha(run(788)/'result.json')=='aec35f6d2296a764cb1c4c3d54d24cc58e3483b46a487e5e8bf1f9b0f5c08bae'
summary=read(run(788)/'result.json')
assert read(run(788)/'final_status.json')['exit']['all_owned_processes_gone']
base=read(run(752)/'plan.json')
path=A/'ed_v780_dec16/train.npy'
assert sha(path)=='7faaeda212550949963c895a7c118a5a2cc3c0e82e7c4a873260f98d85c34dc4'
train=np.load(path,mmap_mode='r')[:,:,0]
ids=train[train>=0]
freq=np.bincount(ids,minlength=199998)
seen=np.flatnonzero(freq)
labels={i:tok.decode([int(i)])for i in seen}
words=[int(i)for i in seen if re.fullmatch(' [A-Za-z]{3,}',labels[i])]
assert len(words)>12000
# External labels used only in the analysis. No access to TEST or any registered final split.
sfile=A/'ed_v710_dec16/scores.json';lineage=A/'ed_v710_dec16/lineage.json'
assert sha(sfile)=='60e163b82d507191013c13585bf3a7adb7e8d241daf58ea436cec967987f4c14'
assert sha(lineage)=='09064467d71a50d29e4008922635ed119850eed3914c288672e73da99bbaa30d'
def state(v,step):
    path=run(v)/('full_%04d'%step)/'layer_00.pt'
    check=read(O/('review781.json'if v==780 else 'review785.json'))[str(v)]['states']
    assert sha(path)==next(z['files'][0] for z in check if z['step']==step)
    return {k:v[0]for k,v in torch.load(path,map_location='cpu',weights_only=True,mmap=True).items()}

# Two text sources kept separate. One sampled occurrence per lemma per corpus.
from data_ed_v779 import indices
from text_ed_v598 import split
from graph_ed_v604 import TYPES
rng=np.random.default_rng(795)
sentences=read(Path(base['challenge']));gold=read(sfile)
assert sha(Path(base['challenge']))=='92dc2531c41d96558e40a1eec844f2c9ef5aecf557656effb2454dc32db4e080'
def udfile(path,expected):
    assert sha(path)==expected
    for block in path.read_text(encoding='utf8').strip().split('\n\n'):
        lines=block.splitlines()
        sid=next(l[12:]for l in lines if l.startswith('# sent_id = '))
        s=next(l[9:]for l in lines if l.startswith('# text = '))
        yield sid,s,[l.split('\t')for l in lines if l.split('\t')[0].isdigit()]
def corpus(which):
    if which=='gum':return udfile(G/'en_gum-ud-dev.conllu','61d02ce27a143e9749118b1b9c314ac3da40f64ec17a6aaff5fc7b42704f7910')
    return udfile(A/'ed_ewt_r217_dec15/en_ewt-ud-dev.conllu','de507882611c54f19934f9a65d654b37f55a5c315da1794b9f13348b28b39c12')
def observed():
    idx={r['sid']:i for i,r in enumerate(gold)if r['use']}
    used=set()
    for part in ['web','gum']:
        for sid,s,rows in corpus(part):
            if sid not in idx:continue
            i=idx[sid];assert s==sentences[i]
            used.add(i)
            enc=tok.encode_ordinary(s)
            spans={};pos=0
            for k,b in enumerate(tok.decode_tokens_bytes(enc)):
                spans[(pos+len(b)-len(b.lstrip()),pos+len(b))]=k;pos+=len(b)
            # Keep a single, unambiguous alphabetic whole token; align no fused contractions.
            for j,r in enumerate(rows):
                f=r[1];lemma=r[2].lower()
                if not re.fullmatch('[a-z]{3,}',f)or not lemma.isascii():continue
                m=list(re.finditer(rb'(?<![A-Za-z])'+f.encode()+rb'(?![A-Za-z])',s.encode()))
                if len(m)!=1:continue
                k=spans.get(m[0].span())
                if k is None or tok.decode([enc[k]])!=' '+f:continue
                head=int(r[6])-1
                h=rows[head] if head>=0 else None
                if r[3] in ['PUNCT','SYM','X']:continue
                if not j or j+1==len(rows):continue
                yield dict(part=part,i=i,j=k,doc=sid.rsplit('-',1)[0],f=f,lemma=lemma,t=enc[k],pos=r[3],
                    role=r[7].split(':')[0],governor=h[2].lower() if h and h[3]=='VERB' else None,
                    direction='root'if h is None else 'L'if head<j else 'R',
                    left=rows[j-1][2].lower(),right=rows[j+1][2].lower(),
                    suffix=f[-2:],length=len(f),count=int(freq[enc[k]]))
    assert len(used)==3329
samples=list(observed());guard()
summary2={'occurrences':len(samples)}
def hashword(s):return hashlib.sha256(('795'+s).encode()).digest()[0]%2
def subset(items):
    # web -> gum or gum -> web. Split globally by lemma to exclude exact lexical matches.
    keep=defaultdict(list)
    for r in items:
        if (r['part']=='web')==bool(hashword(r['lemma'])):continue
        keep[r['lemma']].append(r)
    return [rows[rng.integers(len(rows))]for rows in keep.values()]
sub=subset(samples)
assert len({r['lemma'] for r in sub})==len(sub)
def aff(rows,stage):
    tr=load_arr(stage+'_challenge.npz')
    z=np.zeros((len(rows),1024),np.float32)
    for j,r in enumerate(rows):
        k=tr['offset'][r['i']]+r['j']
        z[j,tr['ix'][k]]=tr['weights'][k]
    return z
def static(rows,stage,step=392):
    z=state(stage,step)
    E=z['table'][[r['t']for r in rows]].float()
    vals,ix=(F.normalize(E)@F.normalize(z['anchors']).T).topk(8,dim=1)
    mu=torch.zeros(len(E),1024).scatter_(1,ix,(18*vals).softmax(1))
    return mu.numpy(),(mu@z['prior']).numpy()
def norm(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
def test(rows,features,task,condition=False):
    usable=np.array([r[task]is not None for r in rows])
    a=np.flatnonzero(usable&np.array([r['part']=='web' for r in rows]))
    b=np.flatnonzero(usable&np.array([r['part']=='gum' for r in rows]))
    assert len(a)>=10 and len(b)>=10
    labels=sorted({r[task]for r in rows if r[task]is not None})
    y=np.array([labels.index(r[task])if r[task]in labels else -1 for r in rows])
    by=defaultdict(list)
    for i in np.concatenate([a,b]):
        r=rows[i];by[r['part'],min(2,(r['length']-3)//3),min(4,int(math.log2(1+r['count']))//2),r['pos']if condition else '-'].append(i)
    perm=np.tile(y,(400,1))
    for ix in by.values():perm[:,ix]=rng.permuted(perm[:,ix],axis=1)
    out=dict(n=[len(a),len(b)])
    for name,Z in features.items():
        sim=norm(Z[a])@norm(Z[b]).T
        # Only compare different surface words as well as different lemmas.
        sim[np.equal.outer([rows[j]['f']for j in a],[rows[j]['f']for j in b])]=-10
        l=b[np.argpartition(-sim,4,axis=1)[:,:5]]
        r=a[np.argpartition(-sim.T,4,axis=1)[:,:5]]
        pairs=np.concatenate((l,r));ix=np.concatenate((a,b))
        o=(y[pairs]==y[ix,None]).mean()
        null=np.concatenate([(d[:,pairs]==d[:,ix,None]).mean((1,2)) for d in np.array_split(perm,10)])
        out[name]=dict(score=round(float(o),6),null=round(float(null.mean()),6),p=round(float((1+sum(null>=o))/401),6),delta_pp=round(100*float(o-null.mean()),3))
    guard();return out
guard()
X={k:aff(sub,k)for k in ('init','780','784')}
X['raw_key'],X['raw_prior']=static(sub,784)
X['init_key'],X['init_prior']=static(sub,784,1)
print(len(samples),len(sub))
for task in ['pos','role','direction','governor','left','right','suffix']:
    q=test(sub,X,task,task not in ('pos','suffix'))
    summary2[task]=q
    print(task,q['n'],{k:[q[k]['delta_pp'],q[k]['p']]for k in X},flush=True)
# Same piece across different documents vs cross-word overlap; one pair per type.
for stage in ('init','780','784'):
    a=aff(samples,stage)
    groups=defaultdict(list)
    for j,r in enumerate(samples):groups[r['t']].append(j)
    pairs=[]
    for t,ix in groups.items():
        for l in ix[1:]:
            if samples[ix[0]]['doc']!=samples[l]['doc']:
                pairs.append((ix[0],l));break
    j,k=zip(*pairs)
    q=norm(a[list(j)]);p=norm(a[list(k)])
    summary2['same_'+stage]=dict(types=len(j),cos=float((q*p).sum(1).mean()),different=float((q*np.roll(p,1,axis=0)).sum(1).mean()))
print([summary2['same_'+s]for s in ('init','780','784')])
save(O/'function795.json',summary2);guard()
