import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1131_dec17'
worker=P/'scripts/check_ed_v1131.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v1119_dec17/split.npz","e66209cf63688c4498a46ad512661b19b62ef9e6c4cef87974c4d738b4d5dec6"],["research/artifacts/ed_v1129_dec17/dev_output.npz","07c745524393b0128c64445fa88e0670d89442fa1e391e4034f68a7d50f4171d"],["research/artifacts/ed_v1129_dec17/transfer_output.npz","c8767b3737c078af5b54b503452f13ecb403f2d9f50b85c41d8df88556129ead"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=6,solve_cap=0,updates=0,deadline_seconds=120,task="Fix obsolete three-arm expectation in V1130. Four English readouts and two swaps on verified two-arm packets, no new model fit.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])