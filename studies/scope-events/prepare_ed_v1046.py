import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1046_dec17'
worker=P/'scripts/check_ed_v1046.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/events_ed_v1033.py',P/'scripts/data_ed_v779.py',P/'scripts/typed_ed_v1046.py']}
for path,d in [["research/artifacts/ed_v778_dec16/fb374d419588a4632f3f557e76b4b70aebbca790","446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"],["research/artifacts/ed_v1033_dec17/training.json","4f3f7672d24357bfe7c933ada8f6a6365cd9699fa6a06b6be0bb9e95ef22b3c9"],["research/artifacts/ed_v1038_dec17/input.json","5fd1b8ab476330cbab635e44cd97aa1074ad28bf8305137803e5646d45e94056"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="New seed variable lengths and polarity controls. Single old diagnosis isolated. Freeze structured inference before creating texts.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])