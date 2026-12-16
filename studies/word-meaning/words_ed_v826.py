from pathlib import Path
import json,hashlib,time,shutil,os,collections,random,itertools,math
os.environ["OPENBLAS_NUM_THREADS"]="1"
from ed_memory_v576 import Watch
w=Watch();w.check(True);t0=time.monotonic()
def guard():
    w.check()
    assert time.monotonic()-t0<100 and shutil.disk_usage('.').free>110*2**30
import numpy as np
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes().decode('utf-8-sig'))
A=Path('research/artifacts/ed_v817_dec16')
D=Path('runs/ed_v819_dec16')
for v in [818,819,821,824]:
    d=Path(f'runs/ed_v{v}_dec16')
    root=read(d/'root_terminal_native.json');end=read(d/'final_status.json')
    assert root['remaining']==[] and len(root['seen'])==4 and root['ownerExit']==0 and end['status']=='COMPLETE'and end['exit']['all_owned_processes_gone']
    assert root['sha']==sha(d/'plan.json')==read(d/'result.json')['plan_SHA']
result=read(D/'result.json')
assert sha(A/'gold.json')=='87a1901a80172bd2c55631a19efdabdf2fbd8722e8dd184daf9ba64722f58e51'
g=read(A/'gold.json');select=read(A/'select.json');inputs=read(A/'inputs.json');train=read(A/'train.json')
classes=g['classes'];rows=g['rows']
seen=set();hits=[];labels=[];tags=[];modal=collections.defaultdict(collections.Counter);allc=collections.Counter()
for i,r in enumerate(rows):
    assert r['ids']==inputs[i]
    for u,v,s,l,y in r['hits']:
        key=tuple(r['ids'][u:v+1])
        if i<2436:
            seen.add(l)
            tags.append([i,v,classes.index(y)])
            modal[key][classes.index(y)]+=1;allc[classes.index(y)]+=1
        else:
            j=select[len(hits)]
            assert [j[0],j[1]]==[i,v] and inputs[j[2]]==list(key) and j[3]==v-u
            hits.append((i,r['doc'],s,l,key,y,r['split']))
            labels.append(classes.index(y)if y in classes else -1)
assert train==tags and len(hits)==1294
Y=np.array(labels);idx=np.arange(len(hits));dev=idx[:1118];new=idx[1118:1166];old=idx[1166:]
unseen=[i for i in dev if hits[i][3]not in seen]
base=np.array([(modal[h[4]]or allc).most_common(1)[0][0]for h in hits])
def groups(xs,key):
    d=collections.defaultdict(list)
    for i in xs:d[key(hits[i])].append(int(i))
    return d
pairs=[]
for k,xs in groups(dev,lambda h:(h[4],h[5][0])).items():
    candidates=[(i,j) for i,j in itertools.combinations(xs,2)if Y[i]!=Y[j]and hits[i][1]!=hits[j][1]]
    if candidates:pairs.append(candidates[0])
def n(z):return int(np.sum(z))
def acc(pred):
    c=pred==Y
    return dict(dev=n(c[dev]),unseen=n(c[unseen]),fresh=n(c[new]),pair=sum(int(c[i]and c[j])for i,j in pairs),changed=sum(int(pred[i]!=pred[j])for i,j in pairs),all4=n(c[new].reshape(-1,4).all(1)))
print(len(unseen),len(pairs),acc(base))
O=Path('../outputs/FDT_WORD_MEANING_20261216_evidence')
m=read(O/'metrics.json')
assert sha(O/'metrics.json')=='3416663cec8a0973aea912967638db125d5509e88a07bcaab1ba512daa1edaf3'
import csv
def check(a,word_anchor=None):
    rng=np.random.default_rng(826)
    vals={}
    for pos in ('n','v'):
        groups_=groups([i for i in dev if hits[i][5][0]==pos],lambda h:h[3])
        ix=[g[0]for g in groups_.values()]
        winners=a['ix'][ix,0]
        y=Y[ix]
        left,right=np.triu_indices(len(ix),1)
        mask=np.array([hits[ix[i]][1]!=hits[ix[j]][1]for i,j in zip(left,right)])
        share=(winners[left]==winners[right])&mask
        l,r=left[share],right[share]
        same=n(y[l]==y[r])
        # Keep train frequency band, BPE length, POS, frequencies of all senses and cluster sizes constant.
        bins=collections.defaultdict(list)
        for j,i in enumerate(ix):
            token=hits[i][4]
            bins[len(token),int(math.log2(1+sum(modal[token].values())))].append(j)
        z=np.repeat(y[None,:],1000,axis=0)
        for g in bins.values():z[:,g]=rng.permuted(z[:,g],axis=1)
        T=np.array([(part[:,l]==part[:,r]).sum(1)for part in np.split(z,50)]).reshape(-1)
        guard()
        vals[pos]=dict(binary=[len(ix),n(share),same,n(mask),n(mask&(y[left]==y[right]))],null_mean=float(T.mean()),null95=np.quantile(T,[.025,.975]).tolist(),random_ge=(1+n(T>=same))/1001)
        if word_anchor is not None:
            conf=np.where(a['ix'][ix]==word_anchor,a['wt'][ix],0).sum(1)
            print(word_anchor,pos,[(hits[ix[j]][3],hits[ix[j]][5],round(float(conf[j]),4))for j in np.argsort(-conf)[:12]if conf[j]>0])
    return vals
data={}
for v in (819,821):
    D=Path('runs/ed_v%d_dec16'%v)
    for f in sorted(D.glob('*_510.npz')):
        assert sha(f)==m['runs'][str(v)]['exports'][f.name]
        name=f.stem
        data[name]=check(dict(np.load(f)),10 if name=='split_510' else 613 if name=='balanced_510'else None)
        assert [d['binary']for d in data[name].values()]==m['conditions'][name]['strongest']
        print(name,[(u['binary'][2],u['null_mean'],u['null95'],u['random_ge'])for u in data[name].values()])
guard()
with (O/'permutation.json').open('x')as fp:json.dump(data,fp,indent=1)
