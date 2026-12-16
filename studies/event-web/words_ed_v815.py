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
        mapping=defaultdict(set);short=set()
        for j,r in enumerate(rows):
            if 'Entity=' not in r[9]:continue
            part=r[9].split('Entity=')[1].split('|')[0]
            for m in re.finditer(r'\((\d+)-([a-z]+)-[^-]+-[ns]+-[^-]+-1-[^()]*\)',part):
                short.add((j,m[2]))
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
            if len(tokens)!=1:continue
            matches=list(re.finditer(rb'(?<![A-Za-z])'+form.encode()+rb'(?![A-Za-z])',s.encode()))
            if len(matches)!=1:continue
            j=spans.get(matches[0].span())
            if j is None or encoded[j]!=tokens[0]:continue
            yield (lemma,tokens[0],r[3],next(iter(types)),i,j,split,(k,next(iter(types)))in short)
guard()
examples=list(tags('train'))+list(tags('dev'))
g=A/'ed_v798_dec16/gold.json'
assert sha(g)=='ab9b7e294b4fa586588b8eda3d16b2b1f58cbe0da8ee5ea901aa17667c568c0c'
assert [list(item[:-1])for item in examples]==read(g)['labels']
single=np.array([q[-1]for q in examples])
cat=sorted(set(q[3]for q in examples))
y=np.array([cat.index(q[3])for q in examples]);N=21370;L=len(y)
dev=np.arange(N,L)
cache=defaultdict(Counter)
for row in examples[:N]:cache[row[1]][row[3]]+=1
pr=np.array([cat.index(cache[t].most_common(1)[0][0])if t in cache else 0 for _,t,*_ in examples])
out={'counts':[int(single[:N].sum()),int(single[N:].sum())],'metrics':{}}
for v in (804,810,813):
    result=read(run(v)/'result.json')
    for arm in result['arms']:
        path=run(v)/(arm+'.npz')
        assert sha(path)==result['exports'][path.name]
        with np.load(path)as f:
            zz=f['logits'][:L].argmax(1)
        m={}
        for name,sl in [('one',dev[single[dev]]),('other',dev[~single[dev]])]:
            m[name]=[int((zz[sl]==y[sl]).sum()),int((pr[sl]==y[sl]).sum()),len(sl)]
        out['metrics'][arm]=m
print(out)
# Verify the actual contexts and constraints of the natural paired comparisons.
x=read(O/'word812.json')['causal']['balanced']['examples']
def locate(k,word):
    return next(i for i in dev if examples[i][4]==k and tok.decode([examples[i][1]]).strip()==word)
ab=np.array([[locate(q['row1'],q['word']),locate(q['row2'],q['word'])]for q in x])
assert len(ab)==111
counts=Counter()
for a,b in ab:
    assert examples[a][1:3]==examples[b][1:3] and y[a]!=y[b]
    counts['both_single'if single[a]and single[b]else 'contains_phrase']+=1
    counts['train_has_both'if all(examples[i][3] in cache[examples[i][1]]for i in [a,b])else 'train_missing_at_least_one']+=1
out['pairs']=counts;print(counts)
# Explicit collapse-loss benchmark
m=torch.load(run(802)/'semantic_336.pt',weights_only=True,map_location='cpu')
ids=m['batches'][-1]
lem=torch.tensor([r[2]for r in read(A/'ed_v798_dec16/train_only_801.json')])
den=lem[ids,None]!=lem[ids][None,:]
t=torch.from_numpy(y)[ids]
use=(den&(t[:,None]==t[None,:])).any(1)
out['collapsed_loss']=float(den.sum(1)[use].float().log().mean())
out['observed_loss']=m['history'][-1][0]
print(out['collapsed_loss'],out['observed_loss'])
guard();save(O/'labels815.json',out)
