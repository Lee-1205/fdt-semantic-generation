import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v921_dec17'
worker=P/'scripts/check_ed_v921.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/model_ed_v901.py',P/'scripts/semantic_sets_v908.py',P/'scripts/scope_ed_v909.py',P/'scripts/growth_ed_v914.py',P/'scripts/theme_ed_v916.py',P/'scripts/local_ed_v918.py',P/'scripts/open_sets_ed_v921.py']}
for path,d in [["research/artifacts/ed_v908_dec17/membership.pt","ca657a12893f6fce5edc6191e662507a1d4b0dce246a3f81b244162905ad9d03"],["research/artifacts/ed_v916_dec17/natural.npz","c13931ee73242e35bd07cde3ea2ebe65f02d08570953804eb4b4db475a9406ef"],["research/artifacts/ed_v914_dec17/tree.npz","f55ecfb4781fbfa5fb3c093bdbe292fcd94e4b26aa578cd29461629807653c78"],["research/artifacts/ed_v918_dec17/model.npz","43e5d814b1904a3b22b673b81cf346de7e2ae3b5ec1fe5eb32d0eaafd631a9a1"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=40,solve_cap=0,updates=0,deadline_seconds=120,task="Standalone new sentences, 4 words x 4 contexts, check scope equivalence in 16-sentence passage.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])