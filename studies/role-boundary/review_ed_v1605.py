"""Verify the terminal V1601 failure and the integrity of already saved intermediates.
Never reclassify that run as passed. No model or inference calls."""
import sys, os, time, hashlib, json, shutil, zipfile
from pathlib import Path
from memory_ed_v1605 import Watch
w=Watch();w.check(True)
start=time.monotonic()
def guard():
    w.check()
    assert __debug__ and time.monotonic()-start<45 and shutil.disk_usage('.').free>82*2**30+513*2**20
A=Path('research/artifacts')
E=Path('../outputs/FDT_ROLE_BOUNDARY_20261221_evidence/')
def art(i):return A/('ed_v%d_dec17'%i)
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as stream:
        for b in iter(lambda:stream.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(f):return json.loads(f.read_text('utf-8-sig'))
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
r=art(1601);lab=art(1600)
for i in [1600,1601]:
    q=art(i);h=read(q/'cpu_preflight_owned/final_status.json');m=read(q/'proposal.json')
    assert h['launches']==1 and h['actual']['identity_verified']and h['exit']['all_owned_processes_gone']
    assert h['worker_exit_code']==int(i==1601)
    assert h['status']==('STOPPED' if i==1601 else 'CPU_PREFLIGHT_PASS')
    for k,v in m['files'].items():guard();assert sha(k)==v
    if i==1600:assert h['report']['plan_SHA']==sha(q/'proposal.json')
assert m['output_mib']==20 and not any(k.endswith('labels.json') for k in m['files'])
log=(r/'cpu_preflight_owned/stderr.log').read_text('utf8')
assert 'line 129' in log and 'output_mib' in log and log.strip().endswith('AssertionError')
total=sum(f.stat().st_size for f in r.rglob('*') if f.is_file())
assert total>20*2**20
sources=read(lab/'source.json');lengths=np.array(list(map(len,sources)))
o=np.r_[0,lengths.cumsum()];J=np.r_[0,(lengths**2).cumsum()]
assert read(r/'report.json')['panel']==dict(rows=624,batches=10,tokens=4784,pairs=38240)
for f in ['panel','states','features']:
    guard()
    with zipfile.ZipFile(r/(f+'.npz'))as z:assert z.testzip()is None
def load(name):return dict(np.load(r/(name+'.npz'),allow_pickle=False))
x=load('features')['X'];s=load('states');a=load('panel')
assert x.shape==(4784,393) and a['hidden'].shape==(4784,160)
assert a['A'].shape==(38240,3) and a['F'].shape==(4784,70)
assert np.array_equal(s['o'],o)and np.array_equal(a['o'],o)and np.array_equal(a['J'],J)
assert np.array_equal(s['g'],a['g'])and s['res'].shape==(4784,192)
assert all(np.isfinite(z).all()for z in [x,*s.values(),*a.values()])
assert np.allclose(x[:,9:201],s['P'])and np.allclose(x[:,201:297],s['C'])
assert s['p'].shape==s['pw'].shape==(4784,24) and s['p'].min()>=0 and s['p'].max()<1024
B=np.load(art(1113)/'bank.npz',allow_pickle=False)['B']
for l in range(0,len(x),256):
    guard()
    i=slice(l,l+256)
    v=np.einsum('nk,nkd->nd',s['pw'][i].astype('f'),B[s['p'][i]])
    assert np.allclose(v/np.maximum(1e-7,np.linalg.norm(v,axis=1,keepdims=True)),s['P'][i])
for field in [a['F'][:,2:53],a['F'][:,53:]]:
    assert np.allclose(field.astype('f').sum(1),1,atol=.001)
for k,(l,h0) in enumerate(zip(o,o[1:])):
    mat=a['A'][J[k]:J[k+1],0].reshape(h0-l,h0-l)
    assert np.allclose(mat.astype('f').sum(1)+a['F'][l:h0,1],1,atol=.001)
guard()
digests={f.name:sha(f)for f in r.iterdir() if f.is_file()}
out=dict(status='STOPPED',reason='post-write output cap',total=total,excess=total-20*2**20,files=digests,
    reviewer=sha(__file__),usable=['states.npz','panel.npz'],original_report=read(r/'report.json'),
    decision='Use only verified numeric outputs under a separate plan. No rerun or extension.')
E.mkdir(exist_ok=True)
with (E/'recovery.json').open('x',encoding='utf8')as f:json.dump(out,f,indent=1)
print(out)
