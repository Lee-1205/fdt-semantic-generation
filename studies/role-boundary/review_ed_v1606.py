"""Verify the terminal V1603 failure and the integrity of already saved intermediates.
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

r=art(1603)
h=read(r/'cpu_preflight_owned/final_status.json')
assert h['status']=='STOPPED' and h['actual']['identity_verified'] and h['exit']['all_owned_processes_gone']
assert "ValueError: 'by' is not in list" in (r/'cpu_preflight_owned/stderr.log').read_text('utf8')
for f,d in read(r/'proposal.json')['files'].items():guard();assert sha(f)==d
for name in ['previous','previous_audit']:
    with zipfile.ZipFile(r/(name+'.npz'))as z:assert z.testzip()is None
p=dict(np.load(r/'previous.npz',allow_pickle=False));u=dict(np.load(r/'previous_audit.npz',allow_pickle=False))
old=np.load(art(1590)/'packet.npz',allow_pickle=False)
for k in old.files:assert np.array_equal(p[k],old[k][:80])
assert np.isfinite(p['alternatives']).all() and not p['number'].any()
assert np.array_equal(p['required'][:,1],p['roles'][:,8].any(1))
ref=np.load(art(1590)/'inspect.npz',allow_pickle=False)
assert np.array_equal(u['group'],ref['group']) and np.array_equal(u['sites'],ref['sites'])
for j,k in enumerate(['full','alternative']):
    assert np.array_equal(u['pred'][:,j,:2],ref[k][:,[0,4]])
idx=u['pred'][:,1]
bank=np.load(art(1571)/'bank.npz',allow_pickle=False)
assert idx.min()>=0 and np.array_equal(bank['out'][idx],p['alternatives'])
guard()
x=dict(status='STOPPED',verified_files={n:sha(r/n) for n in ['previous.npz','previous_audit.npz']},
    rows=len(idx),prior_match=True,reviewer=sha(__file__))
with (E/'previous_recovery.json').open('x',encoding='utf8')as f:json.dump(x,f,indent=1)
print(x)
