import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v937_dec17'
worker=P/'scripts/check_ed_v937.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/packet_ed_v937.py',P/'scripts/model_ed_v895.py']}
for path,d in [["research/artifacts/ed_v936_dec17/packets.pt","b438776f4eb694116699872b346bb71a7161adadfc4842082c2f56d49c262876"],["runs/ed_v895_dec16/early_384.pt","383db9080d041b56857472b61f3606863a8f650dd09a851f693501819c663e6b"],["runs/ed_v784_dec16/full_0392/layer_00.pt","1d373c13e900b532de7518c1263b9922cbef3ba999d4fd2036294c64db9a352b"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=1350,solve_cap=0,updates=0,deadline_seconds=120,task="No input id reads. Checkpoint numeric semantics, re-load only semantic state for decoding. Interventions.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])