import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v939_dec17'
worker=P/'scripts/check_ed_v939.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v937_dec17/meaning.pt","00a7825bec5c64f9a54564d880624de9957da55d3c65f868213579b7029bd224"],["research/artifacts/ed_v938_dec17/readout.pt","7f92dd7844fae8848c5c77696cf941ea206344dda72b9cfe5d5e41fd2b9917fc"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=460,solve_cap=0,updates=0,deadline_seconds=120,task="Separate process with only semantic slots + output weights. No access code for inputs or labels. Random time, count and object swaps.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])