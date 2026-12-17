"""V924. Audit contrast columns and compile separate frozen input matrices."""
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


from theme_ed_v916 import context
def asset(k):return Path('research/artifacts/ed_v'+str(k)+'_dec17')
data=json.loads((asset(923)/'train_audit.json').read_bytes())
used=data['used']
z=np.load(asset(900)/'split.npz')
ids=z['ids'];o=z['offsets']
q=np.load(asset(923)/'positions.npy')
order=np.load(asset(923)/'schedule.npz')['triples']
assert len(q)==34437 and order.shape==(6,32660,3)
assert np.array_equal(np.unique(order),np.arange(len(q)))
assert all(int(ids[k])==w and o[j]<=k<o[j+1] and j<28888 and z0==c for (k,doc,j,w,c,l,sn,pos),z0 in zip(used,z['labels'][q]))
assert np.array_equal(q,[v[0]for v in used])
assert not set(data['reserve_forms'])&set(int(i)for i in ids[q])
targets=np.array([f'{v[5]}%{v[6]}'for v in used])
group=np.array([f'{v[3]}_{v[4]}_{v[5]}'for v in used])
docs=np.array([v[1]for v in used])
assert all(int(hashlib.sha256(('sense923:'+v[5]).encode()).hexdigest(),16)%5 for v in used)
for block in order:
    a,b,c=block.T
    assert len(set(a.tolist()))==32660 and np.array_equal(np.sort(a),np.sort(order[0,:,0]))
    for h,j in [(a,b),(a,c),(b,c)]:assert (docs[h]!=docs[j]).all()and (group[h]==group[j]).all()
    assert (targets[a]==targets[b]).all()and (targets[a]!=targets[c]).all()
guard()
tree=np.load(asset(914)/'tree.npz')
leaves=np.flatnonzero(tree['child'][:,0]<0)
assert len(leaves)==1567
addr=np.full(len(tree['child']),-1,'i');addr[leaves]=np.arange(len(leaves))
def save_arm(k,z,ix,sel,topic):
    a=dict(np.load(asset(914)/(k+'.npz')))
    start=a['offset'][sel];size=a['offset'][sel+1]-start
    assert 0<size.min() and size.max()<=32
    cnt=np.arange(32)
    mask=cnt<size[:,None]
    index=np.where(mask,start[:,None]+cnt,0)
    leaf=np.where(mask,addr[a['leaf'][index]],0).astype('int16')
    wt=np.where(mask,a['wt'][index],0).astype('f')
    assert leaf.min()>=0 and np.allclose(wt.sum(-1),1.,atol=1.e-5)
    feat=z['features'][sel,:224].copy()
    assert np.isfinite(feat).all()and np.isfinite(topic).all()and np.array_equal(z['positions'][sel],ix)
    with (root/(k+'.npz')).open('xb')as f:np.savez(f,feat=feat,topic=topic,leaf=leaf,mass=wt)
    guard()
f=np.load(asset(913)/'fit.npz')
s=np.searchsorted(f['positions'],q)
g=dict(np.load(asset(916)/'natural.npz'))
topic=np.zeros((len(q),605),np.float16)
for j in np.unique(np.searchsorted(o[1:],q,side='right')):
    if j%200==0:guard()
    l,h=o[j:j+2];i,e=np.searchsorted(q,[l,h])
    topic[i:e]=context(ids[l:h],g)[q[i:e]-l]
save_arm('train',f,q,s,topic)
u=np.load(asset(913)/'unlabeled.npz')
sel=np.arange(177907)
t=np.load(asset(916)/'natural_context.npy',mmap_mode='r')
save_arm('held',u,np.arange(o[30894],o[-1]),sel,t)
for i in [0,1400,18000,34436]:
    j=np.searchsorted(o[1:],q[i],side='right')
    assert np.array_equal(topic[i],context(ids[o[j]:o[j+1]],g)[q[i]-o[j]].astype('float16'))
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,full_shapes=True,frozen=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start,features=[sha(root/k)for k in ('train.npz','held.npz')])))
print('CPU_PREFLIGHT_PASS')
