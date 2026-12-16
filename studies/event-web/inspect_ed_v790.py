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
def sources(split):
    if split=='train':
        for j,((sid,genre),rec) in enumerate(zip(read(lineage)['gum'],read(Path(base['natural'])),strict=True)):
            yield sid,j+12544,rec['x']
    else:
        for j,(rec,s) in enumerate(zip(read(sfile),read(Path(base['challenge'])))):
            if rec['use'] and rec['part']=='gum':yield rec['sid'],j,s
def tags(split):
    path=G/('en_gum-ud-'+split+'.conllu')
    assert sha(path)=={'train':'88c410ca6a51ccc79f9536d75feb1633421691165cd191f8137f8b37569a0329','dev':'61d02ce27a143e9749118b1b9c314ac3da40f64ec17a6aaff5fc7b42704f7910'}[split]
    meta={sid:(i,s)for sid,i,s in sources(split)}
    for block in path.read_text(encoding='utf8').strip().split('\n\n'):
        lines=block.splitlines()
        sid=next(l[12:]for l in lines if l.startswith('# sent_id = '))
        if sid not in meta:continue
        i,s=meta[sid]
        assert s==next(l[9:]for l in lines if l.startswith('# text = '))
        rows=[l.split('\t')for l in lines if l.split('\t')[0].isdigit()]
        # Keep uniquely attributed minimal heads. Skip coordinated multi-head annotations.
        mapping=defaultdict(set)
        for j,r in enumerate(rows):
            if 'Entity=' not in r[9]:continue
            part=r[9].split('Entity=')[1].split('|')[0]
            for typ,num in re.findall(r'\(\d+-([a-z]+)-[^-]+-[ns]+-[^-]+-(\d+)-',part):
                k=j+int(num)-1
                if j<=k<len(rows):mapping[k].add(typ)
        encoded=tok.encode_ordinary(s);parts=tok.decode_tokens_bytes(encoded)
        spans={};pos=0
        for k,b in enumerate(parts):
            spans[(pos+len(b)-len(b.lstrip()),pos+len(b))]=k;pos+=len(b)
        if split=='train':assert train[i,:len(encoded)].tolist()==encoded
        # Match a unique surface occurrence if UD multiword expansion would shift offsets.
        for k,types in mapping.items():
            r=rows[k];form=r[1];lemma=r[2].lower()
            if len(types)!=1 or r[3] not in ('NOUN','PROPN') or not re.fullmatch('[A-Za-z]{3,}',form):continue
            tokens=tok.encode_ordinary(' '+form)
            if len(tokens)!=1 or not freq[tokens[0]]:continue
            matches=list(re.finditer(rb'(?<![A-Za-z])'+form.encode()+rb'(?![A-Za-z])',s.encode()))
            if len(matches)!=1:continue
            j=spans.get(matches[0].span())
            if j is None or encoded[j]!=tokens[0]:continue
            yield (lemma,tokens[0],r[3],next(iter(types)),i,j,split)
guard()
examples=list(tags('train'))+list(tags('dev'))
# Unique lemma, unique token, unique type, no repeated word votes. Most frequent single-piece form.
by=defaultdict(list)
for ex in examples:by[ex[0]].append(ex)
units=[];used=set()
for lemma,records in sorted(by.items()):
    if len({z[2:4]for z in records})!=1:continue
    v=Counter(z[1]for z in records).most_common(1)[0][0]
    if v in used:continue
    used.add(v);units.append([z for z in records if z[1]==v])
cats=sorted({row[0][3]for row in units})
Y=np.array([cats.index(r[0][3])for r in units])
indices=np.array([words.index(r[0][1]) for r in units])
text=[r[0][0]for r in units]
strata=defaultdict(list)
for j,r in enumerate(units):
    t=r[0][1]
    strata[r[0][2],labels[t][1].isupper(),min(2,(len(labels[t])-4)//3),min(3,int(math.log2(freq[t]))//2)].append(j)
guard()
# Fixed permutation controls preserve POS, case, length bucket and training frequency bucket.
perm=np.tile(Y,(500,1));rng=np.random.default_rng(788)
for j in strata.values():
    perm[:,j]=rng.permuted(perm[:,j],axis=1)
def measure(features,top=8):
    # Sparse weights. Sum different-lemma pairs with the same label per anchor.
    n=len(features);assert n==len(Y)
    col=np.argpartition(-features,top-1,axis=1)[:,:top]
    weight=np.take_along_axis(features,col,axis=1)
    weight=weight/np.maximum(1e-12,weight.sum(1,keepdims=True))
    nz=weight.ravel()>0
    cols=col.ravel()[nz];weights=weight.ravel()[nz].astype(float)
    ids=np.repeat(np.arange(n),top)[nz]
    sq=np.bincount(cols,weights=weights**2,minlength=1024)
    den=np.bincount(cols,weights=weights,minlength=1024)**2-sq
    def num(y):
        a=np.bincount(cols*len(cats)+y[ids],weights=weights,minlength=1024*len(cats)).reshape(1024,-1)
        return (a*a).sum(1)-sq
    actual=num(Y);rate=actual.sum()/den.sum()
    sim=np.stack([num(y)for y in perm])
    null=sim.sum(1)/den.sum()
    p=((sim>=actual-1e-10).sum(0)+1)/501
    return dict(match=float(rate),null=float(null.mean()),q025_q975=np.quantile(null,[.025,.975]).tolist(),
        p_one=float((1+(null>=rate).sum())/501),usable=int((den>0.01).sum())),(actual,den,p,cols,weights,ids)
def details(matrix):
    score,(num,den,p,cols,weights,ids)=measure(matrix)
    top=[Counter()for j in range(1024)]
    vocab=[Counter()for j in range(1024)]
    for j,v,i in zip(cols,weights,ids):
        top[j][cats[Y[i]]]+=v;vocab[j][text[i]]+=v
    return score,[(len(vocab[j]),top[j].most_common(1)[0][0]if top[j]else '',round(num[j]/den[j],4)if den[j]>.01 else '',round(p[j],4),' '.join(k for k,_ in vocab[j].most_common(8)))for j in range(1024)]
def dense(records):
    arr=records['ix'];wt=records['weights'];idx=records['offset']
    return arr,wt,idx
def contextual():
    tr=load_arr('784_train_set.npz');dev=load_arr('784_challenge.npz')
    Z=np.zeros((len(units),1024))
    for j,unit in enumerate(units):
        for _,t,_,_,row,col,split in unit:
            r=tr if split=='train' else dev
            k=r['offset'][row]+col
            Z[j,r['ix'][k]]+=r['weights'][k]/len(unit)
    return Z,tr,dev
def reverse(tr,dev):
    buf=[]
    for data,T in [(tr,ids),(dev,np.asarray(np.load(A/'ed_v780_dec16/input.npy')[:,:,0]))]:
        T=T[T>=0]
        # Top 8 via grouped sparse token counts. Report all pieces, punctuation included.
        flat=data['ix'].ravel();f=np.argsort(flat)
        idx=np.searchsorted(flat[f],np.arange(1025));mass=data['weights'].ravel()
        out=[]
        for j in range(1024):
            sl=f[idx[j]:idx[j+1]];t=T[sl//8];unique,inv=np.unique(t,return_inverse=True)
            v=np.bincount(inv.ravel(),weights=mass[sl]);top=np.argsort(-v)[:10]
            def show(y):
                z=tok.decode([int(y)]);return ('_'+z[1:]if z.startswith(' ')else z)
            out.append((len(sl),len(unique),round(v.sum(),4),' | '.join('%s %.2f'%(show(unique[i]),v[i]) for i in top)))
        buf.append(out);guard()
    return buf
def state(v,step):
    path=run(v)/('full_%04d'%step)/'layer_00.pt'
    check=read(O/('review781.json'if v==780 else 'review785.json'))[str(v)]['states']
    assert sha(path)==next(z['files'][0] for z in check if z['step']==step)
    return {k:v[0]for k,v in torch.load(path,map_location='cpu',weights_only=True,mmap=True).items()}
def isolated(z):
    # Static lexical projection: remove the contextual delta from q.
    E=z['table'][words].float();K=z['anchors'];V=z['prior']
    scores=(F.normalize(E)@F.normalize(K).T)
    def best(a):
        top=a.topk(10,dim=0).indices.T.tolist()
        return [' '.join(labels[words[i]].strip()for i in row)for row in top]
    keys=best(scores)
    z1=scores[indices];v,k=z1.topk(8,1)
    static=torch.zeros_like(z1).scatter_(1,k,(18*v).softmax(1)).numpy()
    del scores
    # D lexical projection of a pure prior cell with K_C=0. Matrix evaluation, no text input.
    h=F.pad(V,(0,256))
    for index in [0,1,3]:
        W,b=z['decode.%d.weight'%index],z['decode.%d.bias'%index]
        h=F.layer_norm(h,(384,),W,b) if index==0 else F.linear(h,W,b)
        if index==1:h=F.gelu(h)
    logits=(F.normalize(h)@E.T).T*44
    top=best(logits)
    # For each lemma, which eight pure cells most strongly favor it?
    return static,logits[indices].softmax(1).numpy(),keys,top
guard()
Z,tr,dev=contextual()
observed,context=details(Z)
tables=reverse(tr,dev)
result=dict(n=len(units),types=Counter(cats[y] for y in Y),words=len(words),observed=observed,static={})
print(result)
for v in [780,784]:
    u=state(v,1);z=state(v,392)
    result[str(v)]={k:dict(changed=int((u[k]!=z[k]).any(dim=1).sum()),mean_cos=float(F.cosine_similarity(u[k],z[k]).mean())) for k in ('anchors','prior')}
    for step,model in [(1,u),(392,z)]:
        key,val,s1,s2=isolated(model)
        q,krows=details(key);t,vrows=details(val)
        result['static'][str(v)+'_'+str(step)]=dict(key=q,prior=t)
        guard()
target=O/'anchor_table790.csv'
with target.open('x',encoding='utf-8-sig',newline='')as f:
    writer=csv.writer(f)
    writer.writerow(['anchor_id','static_key_candidates','pure_prior_output_candidates','key_lemmas','key_type','key_same','key_raw_p','key_semantic_heads','value_lemmas','value_type','value_same','value_raw_p','value_semantic_heads','routed_lemmas','routed_type','routed_same','routed_raw_p','routed_heads','train_hits','train_piece_types','train_mass','train_top','dev_panel_hits','dev_panel_types','dev_panel_mass','dev_panel_top'])
    def safe(v):
        if isinstance(v,str)and v.lstrip().startswith(('=','+','-','@')):return "'"+v
        return v
    for j in range(1024):writer.writerow([safe(x) for x in [j,s1[j],s2[j],*krows[j],*vrows[j],*context[j],*tables[0][j],*tables[1][j]]])
result['raw_p_lt_01']=[int(sum(row[0]>=8 and row[3]<.01 for row in s)) for s in (krows,vrows,context)]
result['seconds']=time.monotonic()-start
# Distributed controls: vectors of different lemma types, nearest 10 by cosine.
# Average the activated persistent value over that lemma's occurrences (no K_C values in this vector).
def neighbors(V):
    h=F.normalize(torch.tensor(np.asarray(V),dtype=torch.float32),dim=1)
    sim=h@h.T
    sim.fill_diagonal_(-10)
    ix=sim.topk(10,dim=1).indices.numpy()
    actual=(Y[ix]==Y[:,None]).mean()
    null=np.concatenate([(y[:,ix]==y[:,:,None]).mean((1,2))for y in np.array_split(perm,25)])
    return dict(rate=float(actual),null=float(null.mean()),q95=np.quantile(null,[.025,.975]).tolist(),p=float((1+(null>=actual).sum())/501))
result['neighbors']={}
for step in [1,392]:
    z=state(784,step)
    E=z['table'][np.array(words)[indices]].float()
    sim=F.normalize(E)@F.normalize(z['anchors']).T
    vals,ii=sim.topk(8,dim=1)
    mu=torch.zeros_like(sim).scatter_(1,ii,(18*vals).softmax(1))
    for name,mat in [('emb',E),('static_key',mu),('static_prior',mu@z['prior'])]:
        result['neighbors'][name+str(step)]=neighbors(mat)
    guard()
result['neighbors']['routed_prior']=neighbors(Z@z['prior'].numpy())
result['neighbors']['routed_membership']=neighbors(Z)
result['seconds']=time.monotonic()-start
guard();save(O/'anchor_audit790.json',result)
print(result)
