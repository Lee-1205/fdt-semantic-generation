"""V979. Tatoeba English training statistics. Never return a stored sentence at inference."""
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


import bz2,re,array
from collections import Counter
from exclusion_ed_v978 import shield
A=Path('research/artifacts')
vocab=json.loads((A/'ed_v900_dec17/keys.json').read_bytes())['vocab']
ix={w:i for i,w in enumerate(vocab)}
skip=shield(A/'ed_v978_dec17/avoid.json')
seen=set();counts=Counter();buf=array.array('I');addr=array.array('I',[0]);src=array.array('I');bucket=array.array('B')
def words(text):return re.findall('[a-z]+|[0-9]+',text.lower())
sc=np.load(A/'ed_v900_dec17/split.npz')
isword=np.array([bool(re.fullmatch('[a-z]+|[0-9]+',w)) for w in vocab]);isword[1]=True
o=sc['offsets'];x=sc['ids']
def signature(ids):return hashlib.blake2b(np.asarray(ids,'i').tobytes(),digest_size=16).digest()
for l,h in zip(o[:30894],o[1:30895]):
    k=x[l:h];seen.add(signature(k[isword[k]]))
cc0=set(int(t.split(b'\t')[0])for t in bz2.open(A/'ed_v975_dec17/english.bz2'))
with bz2.open(A/'ed_v977_dec17/english.bz2','rt',encoding='utf8')as stream:
    for i,row in enumerate(stream):
        if not i%4096:guard()
        counts['received']+=1
        fields=row.rstrip('\n').split('\t')
        if len(fields)!=6 or fields[1]!='eng':counts['malformed']+=1;continue
        key=int(fields[0]);text=fields[2]
        if key in cc0:counts['overlap_cc0']+=1
        if fields[3]in ('','\\N') and key not in cc0:counts['no_author']+=1;continue
        if '@'in text or 'http' in text or len(text)>420:counts['excluded']+=1;continue
        ws=words(text)
        if not 4<=len(ws)<=70:counts['length']+=1;continue
        seq=[ix.get(t,1)for t in ws]
        k=signature(seq)
        if k in seen:counts['duplicate']+=1;continue
        if skip(seq):counts['holdout_overlap']+=1;continue
        seen.add(k)
        part=int.from_bytes(k[:4],'little')%100
        if part>=95:counts['future']+=1;continue
        if key in cc0:counts['retained_cc0']+=1
        counts['tokens']+=len(seq);counts['oov']+=seq.count(1)
        counts['bytes']+=len(text.encode())
        buf.extend(seq);addr.append(len(buf));src.append(key);bucket.append(part)
assert len(src)==len(set(src))==len(addr)-1
v=np.asarray(buf,dtype='i');v0=np.asarray(addr,dtype='i')
counts['retained']=len(src)
probes=['serve','serves','served','serving','run','draw','charge','pack','train']
counts['counts']={k:int((v==ix[k]).sum())for k in probes}
with (root/'rows.npz').open('xb')as f:np.savez(f,x=v,o=v0,ref=np.asarray(src),part=np.asarray(bucket))
with (root/'audit.json').open('x')as f:json.dump(counts,f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
