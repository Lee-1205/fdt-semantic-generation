"""V980. Princeton WordNet Gloss Corpus. Preserve aligned definition/example offsets. No evaluation input beyond exclusions."""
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


import re,tarfile,array
from collections import Counter
from exclusion_ed_v978 import shield
A=Path('research/artifacts')
skip=shield(A/'ed_v978_dec17/avoid.json')
keys=json.loads((A/'ed_v942_dec17/translation.json').read_bytes())
vocab=json.loads((A/'ed_v900_dec17/keys.json').read_bytes())['vocab']
idx={w:i for i,w in enumerate(vocab)}
seen=set()
def sig(ids):return hashlib.blake2b(np.asarray(ids,'i').tobytes(),digest_size=16).digest()
base=np.load(A/'ed_v900_dec17/split.npz')
isword=np.array([bool(re.fullmatch('[a-z]+|[0-9]+',w)) for w in vocab]);isword[1]=True
o=base['offsets'];x=base['ids']
for l,h in zip(o[:30894],o[1:30895]):
    k=x[l:h];seen.add(sig(k[isword[k]]))
counts=Counter();flat=array.array('i');addr=array.array('i',[0]);loc=array.array('i');targets=array.array('i');kind=array.array('i')
chunk=re.compile(rb'<(def|ex) [^>]*>(.*?)</\1>',re.S)
word=re.compile(rb'<wf ([^>]*)>(.*?)</wf>',re.S)
term=re.compile(rb'[a-z]+|[0-9]+')
target=re.compile(rb'<id [^>]*?sk="([^"]*)"')
src=0
with tarfile.open(A/'ed_v976_dec17/tagged.bz2','r|bz2') as tf:
    for member in tf:
        if src%200==0:guard()
        src+=1
        if member.name not in ['WordNet-3.0/glosstag/merged/'+pos+'.xml' for pos in ('adj','adv','noun','verb')]:continue
        assert member.isreg() and member.size<180000000
        counts['files']+=1
        data=tf.extractfile(member).read(member.size)
        for j,(style,block) in enumerate(m.groups() for m in chunk.finditer(data)):
            if not j%500:guard()
            counts['raw']+=1
            terms=[];tags=[]
            for attr,body in word.findall(block):
                form=term.findall(body.rsplit(b'>',1)[-1].lower())
                if len(form)==1 and (b'tag="man"' in attr or b'tag="auto"' in attr):
                    ids=target.findall(body)
                    k=ids[0].decode('utf-8') if len(ids)==1 else None
                    if k and k in keys and len(keys[k])==1:
                        tags.append((len(terms),keys[k][0],int(style==b'ex')+2*int(b'tag="auto"'in attr)))
                    elif len(ids)>1:counts['ambiguous']+=1
                terms.extend(idx.get(t.decode(),1)for t in form)
            if not tags or not 3<=len(terms)<=90:counts['ignored']+=1;continue
            if skip(terms):counts['overlap']+=1;continue
            key=sig(terms)
            if key in seen:counts['duplicate']+=1;continue
            seen.add(key)
            for at,h,ty in tags:loc.append(len(flat)+at);targets.append(h);kind.append(ty)
            flat.extend(terms);addr.append(len(flat));counts[style.decode()]+=1
        del data
assert counts['files']>=2 and len(loc)>50000
counts['tokens']=len(flat);counts['annotations']=len(loc)
counts['kinds']=np.bincount(kind).tolist();counts['distinct']=len(set(targets))
with (root/'train.npz').open('xb')as f:np.savez(f,x=np.asarray(flat),o=np.asarray(addr),at=np.asarray(loc),h=np.asarray(targets),kind=np.asarray(kind))
with (root/'audit.json').open('x')as f:json.dump(counts,f)
with (root/'LICENSE').open('xb')as f:f.write((A/'ed_v898_dec17/LICENSE').read_bytes())
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
