import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1107_dec17'
worker=P/'scripts/check_ed_v1107.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/signed_ed_v1107.py',P/'scripts/read_ed_v1102.py']}
for path,d in [["research/artifacts/ed_v1102_dec17/probe.npz","c97a65b29730f5796d5d6bf28629be36810425174335e0fd10fa9727a4af3e7a"],["research/artifacts/ed_v1100_dec17/fit.npz","5f01b1529c63992a2502fbb6dd831b2ffb55fefd6f9c665c00d783dfd1af936d"],["research/artifacts/ed_v1100_dec17/dev.npz","cc718620b67752490a837b782b1fd8e5b0e12b39c33d1d3a5e99f47fce1e64da"],["research/artifacts/ed_v900_dec17/split.npz","407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23"],["research/artifacts/ed_v1101_dec17/targets.npz","ab8d9d8af66c8447325839ba62cb17e420ce9a67c64922050822baeb9b97462e"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=8,solve_cap=0,updates=0,deadline_seconds=120,task="Frozen symmetric and signed features for 48797 training sites and the full development stream. Two passes plus three checks per part.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])