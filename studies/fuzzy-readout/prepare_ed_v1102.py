import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1102_dec17'
worker=P/'scripts/check_ed_v1102.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/read_ed_v1102.py']}
for path,d in [["research/artifacts/ed_v1100_dec17/fit.npz","5f01b1529c63992a2502fbb6dd831b2ffb55fefd6f9c665c00d783dfd1af936d"],["research/artifacts/ed_v1101_dec17/targets.npz","ab8d9d8af66c8447325839ba62cb17e420ce9a67c64922050822baeb9b97462e"],["research/artifacts/ed_v1096_dec17/model.npz","d1febf974b658b25b3092c1e06b3f62772a7adafb9e5139b4c7a38deefcd9e94"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=2,solve_cap=3,updates=0,deadline_seconds=120,task="Fit three bounded CPU ridge probes (form, shared prior+form, prior+form+context). Frozen upstream; no neural updates. Three solves and one train feature pass plus repeat slice.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])