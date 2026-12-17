import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1101_dec17'
worker=P/'scripts/check_ed_v1101.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v942_dec17/translation.json","f21d86173cee4fb0fdd32579812e97b89d1a1a1e268bc494d9aa4d7f65549e67"],["research/artifacts/ed_v898_dec17/wordnet31.zip","2a9e7da7d0c17ad875e4171a4d28ae17ab6969c7d67f1cf0f59d65c66d0fdd37"],["research/artifacts/ed_v1087_dec17/train.npz","e2461ef91602da8744cc7ed4571e8f639631acd57d2d7750fe368199e90e2020"],["research/artifacts/ed_v1100_dec17/fit_audit.npz","89be668dcf5fba80c6dc0db480c9efa7639edde01646abd60c8ffdcdaaf18783"],["research/artifacts/ed_v1096_dec17/model.npz","d1febf974b658b25b3092c1e06b3f62772a7adafb9e5139b4c7a38deefcd9e94"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Build dictionary parent targets from natural training labels only, withhold both root partitions. No per-word exceptions or development labels.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])