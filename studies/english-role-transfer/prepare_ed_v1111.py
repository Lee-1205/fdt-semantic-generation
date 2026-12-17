import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1111_dec17'
worker=P/'scripts/check_ed_v1111.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v1107_dec17/dev.npz","2c5b705f4e709cbdea46bc2603d7716db4c5e873fffd1cd932e3d70ed4475431"],["research/artifacts/ed_v1108_dec17/weights.npz","489a25215912afc3cd79e3fc74f12b3515f07b07273494c8728e07d0cb72ecd9"],["research/artifacts/ed_v1110_dec17/weights.npz","e9b2288ada24e8aeb0312c8742ad22cb90384ef688a319dd554a4b561dd0340b"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=6,solve_cap=0,updates=0,deadline_seconds=120,task="Read all numeric inputs on two rebalanced heads. Flip only the signed components of each and the direction-only head. Five passes plus one repeat slice.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])