import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1127_dec17'
worker=P/'scripts/check_ed_v1127.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v1119_dec17/split.npz","e66209cf63688c4498a46ad512661b19b62ef9e6c4cef87974c4d738b4d5dec6"],["research/artifacts/ed_v1126_dec17/dev_output.npz","cdf9cac2358dde75c7b7084c6cf1a349c2cc7bad643a78723e0df1644d830b95"],["research/artifacts/ed_v1126_dec17/transfer_output.npz","bfd63b376ffebe60adb82241066f5c4f06d9e7763bb91b568ff8598d0845b44d"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=8,solve_cap=0,updates=0,deadline_seconds=120,task="Frozen English weights on the new role vectors only, with peripheral sentence cue removed at spelling. Six readouts, two participant swaps.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])