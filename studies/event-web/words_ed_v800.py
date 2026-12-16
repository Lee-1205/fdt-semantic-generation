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
    if time.monotonic()-start>220 or shutil.disk_usage(P).free<105*2**30:raise RuntimeError('audit bound')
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


assert sha(run(799)/'result.json')=='cf6709397856cdfbfe063886c3070c5226d7955b199fbf1c915d75fc68c4a920'
assert read(run(799)/'final_status.json')['exit']['all_owned_processes_gone']
datafile=run(799)/'features.npz'
assert sha(datafile)==read(run(799)/'result.json')['exports'][datafile.name]
gfile=A/'ed_v798_dec16/gold.json'
assert sha(gfile)=='ab9b7e294b4fa586588b8eda3d16b2b1f58cbe0da8ee5ea901aa17667c568c0c'
gold=read(gfile);rows=gold['labels'];L=len(rows)
assert L==24932
with np.load(datafile,allow_pickle=False)as f:
    X={k:torch.from_numpy(f[k].astype(np.float32)if k not in ['ix','ids'] else f[k].astype(np.int64))for k in f.files}
assert [r[1]for r in rows]==X['ids'][:L].tolist()
pairs=X['ids'][L:].reshape(32,4)
assert (pairs==pairs[:,:1]).all()
names=[s.split('|')[0]for s in gold['spec'].splitlines()]
assert [tok.decode([t]).strip()for t in pairs[:,0].tolist()]==names
z=state(784,392)
emb=z['table'][X['ids']].float()*11
K=z['anchors'];V=z['prior']
def unit(x):return F.normalize(x.float(),dim=-1)
def routing(q,K=K):
    vals,ix=(unit(q)@unit(K).T).topk(8,-1)
    return torch.zeros(len(q),1024).scatter_(1,ix,(18*vals).softmax(-1))
rho=torch.zeros(len(emb),1024).scatter_(1,X['ix'],X['w'])
assert (rho@V-X['kp']).abs().max()<.005
eps=1e-7
def overlap(R):return float(((rho>0)&(R>0)).sum(-1).float().mean()/8)
guard()
# Correspondence under three pairings of 4 contexts per word. Equal weight per word.
def senses(x):
    a=unit(x[L:]).reshape(32,4,-1)
    sim=(a@a.transpose(1,2)).numpy()
    patterns=np.stack([(sim[:,0,j]+sim[:,u,v])*.5 for j,u,v in [(1,2,3),(2,1,3),(3,1,2)]],1)
    delta=patterns[:,0]-patterns[:,1:].mean(1)
    rng=np.random.default_rng(801)
    null=1.5*(patterns[np.arange(32),rng.integers(3,size=(9999,32))]-patterns.mean(1)).mean(1)
    eq=np.abs(patterns.max(1,keepdims=True)-patterns)<1e-6
    return dict(same=float(patterns[:,0].mean()),other=float(patterns[:,1:].mean()),correct=int((eq[:,0]&(eq.sum(1)==1)).sum()),tied=int((eq.sum(1)>1).sum()),fraction=float((eq[:,0]/eq.sum(1)).mean()),margin=float(delta.mean()),p=float((1+(null>=float(delta.mean())-1e-7).sum())/10000),word_margin=dict(zip(names,delta.tolist())))
cats=sorted({r[3]for r in rows})
Y=np.array([cats.index(r[3])for r in rows])
trainix=np.array([i for i,r in enumerate(rows)if r[-1]=='train'])
known={rows[i][0]for i in trainix};knownID={rows[i][1]for i in trainix}
idx=[];ref=[];used=set()
for i,r in enumerate(rows):
    if r[0] in used:continue
    if r[-1]=='train':ref.append(i)
    elif r[0]not in known and r[1] not in knownID:idx.append(i)
    else:continue
    used.add(r[0])
assert not {rows[i][1] for i in ref}&{rows[i][1]for i in idx}
# Strict: exclude any lemma or surface form in the E/D training texts or either training treebank.
from text_ed_v598 import split
seenwords=set()
for name in ('natural','train','parallel'):
    for row in read(Path(base[name])):seenwords.update(t.lower()for t in split(row['x']))
for g in (G/'en_gum-ud-train.conllu',A/'ed_ewt_r217_dec15/en_ewt-ud-train.conllu'):
    for line in g.read_text(encoding='utf8').splitlines():
        ts=line.split('\t')
        if ts[0].isdigit():seenwords.add(ts[2].lower())
def strict(i):
    r=rows[i]
    return not freq[r[1]]and r[0]not in seenwords and tok.decode([r[1]]).strip().lower()not in seenwords
hidden=np.array([strict(i)for i in idx])
def bucket(i):
    r=rows[i];f=tok.decode([r[1]]).strip()
    return (r[2],f[0].isupper(),min(2,(len(f)-3)//3),min(2,int(math.log2(1+freq[r[1]]))))
def permutations(ii):
    by=defaultdict(list)
    for j,i in enumerate(ii):by[bucket(i)].append(j)
    rng=np.random.default_rng(800)
    perm=np.tile(Y[ii],(1999,1))
    for b in by.values():perm[:,b]=rng.permuted(perm[:,b],axis=1)
    return perm
P0=permutations(idx);P1=permutations(np.array(idx)[hidden])
def compare(y,neigh,sim):
    obs=(neigh==y[:,None]).mean()
    null=(neigh[None,:,:]==sim[:,:,None]).mean((1,2))
    return dict(rate=float(obs),null=float(null.mean()),delta_pp=float(100*(obs-null.mean())),p=float((1+sum(null>=obs))/2000))
def evaluate(feat):
    guard()
    sim=(unit(feat[idx])@unit(feat[ref]).T)
    near=Y[np.asarray(ref)[sim.topk(10,1).indices.numpy()]]
    return dict(sense=senses(feat),newlemma=compare(Y[idx],near,P0),strict=compare(Y[idx][hidden],near[hidden],P1))
# Natural within-token comparisons in separate documents. Multiple entity types are a proxy.
doc={}
def docids():
    for j,(sid,_) in enumerate(read(lineage)['gum']):doc['train',j+12544]=sid.rsplit('-',1)[0]
    for j,rec in enumerate(read(sfile)):
        if rec['use']and rec['part']=='gum':doc['dev',j]=rec['sid'].rsplit('-',1)[0]
docids()
def triples():
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r[1],r[2]].append(i)
    out=[]
    for group in groups.values():
        for i in group:
            if rows[i][-1]!='dev':continue
            alt=[j for j in group if rows[j][-1]=='train' and doc[rows[j][-1],rows[j][-3]]!=doc[rows[i][-1],rows[i][-3]]]
            a=[j for j in alt if Y[j]==Y[i]];b=[j for j in alt if Y[j]!=Y[i]]
            if a and b:
                out.append((i,a[0],b[0]));break
    return np.asarray(out)
tri=triples()
def pairtest(feat):
    a,b,c=unit(feat[tri.T])
    d=((b-c)*a).sum(-1).numpy()
    return dict(wins=int(sum(d>1e-6)),ties=int(sum(np.abs(d)<=1e-6)),margin=float(d.mean()))
guard()
def test(k,Z,out):
    r=evaluate(Z);r['triples']=pairtest(Z);out[k]=r
    print(k,*(round(r[v]['delta_pp'],2)for v in ('newlemma','strict')),r['sense']['correct'],r['sense']['tied'],round(r['sense']['margin'],5),r['sense']['p'],r['triples']['wins'],flush=True)
if __name__=='__main__':
    res=dict(n=len(idx),strict=int(hidden.sum()),refs=len(ref),triples=len(tri),labeled=len(trainix),types=cats,
             norm_ratio_median=float((emb[:L].norm(dim=1)/X['q'][:L].norm(dim=1)).median()),orig=overlap(routing(X['q']+emb)),static=overlap(routing(emb)),drop=overlap(routing(X['q'])))
    print(res)
    res['layers']={};out=res['layers']
    for k,Z in [('lex',emb),('encoder',X['h']),('context_query',X['q']),('mixed_query',X['q']+emb),('membership',rho),('prior',X['kp']),('value',X['v']),('context_memory',X['kc'])]:test(k,Z,out)
    for a in (0,.25,.5):
        test('lex'+str(a),routing(X['q']+a*emb),out)
    test('control_key',routing(X['q'],torch.randn(K.shape,generator=torch.Generator().manual_seed(800))),out)
    save(O/'word800.json',res)
    guard()
