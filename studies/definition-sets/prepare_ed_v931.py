import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v931_dec17'
worker=P/'scripts/check_ed_v931.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/model_ed_v895.py',P/'scripts/data_ed_v779.py',P/'scripts/agreement_ed_v931.py']}
for path,d in [["runs/ed_v895_dec16/early_384.pt","383db9080d041b56857472b61f3606863a8f650dd09a851f693501819c663e6b"],["runs/ed_v784_dec16/full_0392/layer_00.pt","1d373c13e900b532de7518c1263b9922cbef3ba999d4fd2036294c64db9a352b"],["runs/ed_v894_dec16/features.npz","31e332efe8b1162f063905dff629520544fa7831fc15dbc788bce6e82909b3fe"],["research/artifacts/ed_v895_data_dec16/guide.json","cbd28a20e05e1e16e67465422db415d9a3834f5d5df0c5877a5ef130e72f044d"],["runs/ed_v911_dec17/features.npz","b191b805a45cfe66927b3c38577884bd520b30a9644415b52d27030673637078"],["research/artifacts/ed_v929_dec17/graph.npz","78b84399f21701bb8ec9928b158591511ac1b481bddd3c5a940a6d4451335f0a"],["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v778_dec16/fb374d419588a4632f3f557e76b4b70aebbca790","446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"],["research/artifacts/ed_v930_dec17/output.npz","67d50c6ee29d882c246d23eedfef314cbaa68019a1a10999fcc6e50572fc7e05"],["research/artifacts/ed_v930_dec17/bridge.pt","150b938f452dc27c635004d609c508d0d85696267fb045efd98d8d6e8b4023e0"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=360,solve_cap=0,updates=0,deadline_seconds=120,task="Frozen roles. Factorial semantic contrast x grammar checks. All decoder interventions. No gold labels.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])