import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v900_dec17'
worker=P/'scripts/induce_ed_v900.py'
w=Watch();w.check(True)
assert sha(worker)=='16255cbf781543805afe7eef103caede45e3ecf750312b6e11f7b0647cfaf5b9'
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/data_ed_v779.py']}
for path,d in [
 ('runs/ed_v882_dec16/features.npz','6735d7ee244f58a1223f82a924dd7e7cd24c16288cc1e659f05e239bc53f64ec'),
 ('research/artifacts/ed_v881_dec16/supervision.json','60656dc4d87dc9b8639b960691465a9f66d125232d59758d0192378b3613708f'),
 ('research/artifacts/ed_v898_dec17/wordnet31.zip','2a9e7da7d0c17ad875e4171a4d28ae17ab6969c7d67f1cf0f59d65c66d0fdd37'),
 ('research/artifacts/ed_v898_dec17/semcor.zip','126fa2e829ab63edd5b3fd9de45ef1d60d6880e01e25abc55b5ac7918a824655')]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task='Build independent document split and 1024 fuzzy hubs using all senses without sense ordering, no neural training, labels of held panels separate.')
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])