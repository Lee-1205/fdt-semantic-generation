import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v912_dec17'
worker=P/'scripts/check_ed_v912.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/model_ed_v895.py',P/'scripts/data_ed_v779.py',P/'scripts/bridge_ed_v911.py']}
for path,d in [["runs/ed_v895_dec16/early_384.pt","383db9080d041b56857472b61f3606863a8f650dd09a851f693501819c663e6b"],["runs/ed_v784_dec16/full_0392/layer_00.pt","1d373c13e900b532de7518c1263b9922cbef3ba999d4fd2036294c64db9a352b"],["runs/ed_v894_dec16/features.npz","31e332efe8b1162f063905dff629520544fa7831fc15dbc788bce6e82909b3fe"],["research/artifacts/ed_v895_data_dec16/guide.json","cbd28a20e05e1e16e67465422db415d9a3834f5d5df0c5877a5ef130e72f044d"],["research/artifacts/ed_v898_dec17/wordnet31.zip","2a9e7da7d0c17ad875e4171a4d28ae17ab6969c7d67f1cf0f59d65c66d0fdd37"],["runs/ed_v911_dec17/features.npz","b191b805a45cfe66927b3c38577884bd520b30a9644415b52d27030673637078"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=1140,solve_cap=0,updates=0,deadline_seconds=120,task="TR-only cues scoped to events, pronoun scope intervention on 1024 old and 768 new. Graph only, structural only, both + scoped polarity, and 3 interventions. No updates.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])