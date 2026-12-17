from pathlib import Path
import sys,time,shutil,hashlib,json
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1263_dec17'
worker=P/'scripts/check_ed_v1263.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>108*2**30+3*2**20
files={str(p):sha(p)for p in [worker,Path(__file__).resolve()]+[P/k for k in ["scripts/owned_pre_ed_v788.py","scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","scripts/change_ed_v1263.py","scripts/edges_ed_v1254.py","scripts/metric_ed_v1231.py","scripts/product_ed_v1232.py","scripts/share_ed_v1240.py","scripts/compare_ed_v1242.py","scripts/contrast_ed_v1245.py","research/artifacts/ed_v1107_dec17/dev.npz","research/artifacts/ed_v1231_dec17/basis.npz","research/artifacts/ed_v1232_dec17/matrix.npz","research/artifacts/ed_v1242_dec17/read.npz","research/artifacts/ed_v1248_dec17/model.npz","research/artifacts/ed_v1100_dec17/dev.npz","research/artifacts/ed_v1254_dec17/edges.npz","research/artifacts/ed_v1262_dec17/change.npz"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=51,solve_cap=0,output_mib=3,updates=0,deadline_seconds=120,task="V1263. Evaluate fixed residual and control against all 1662 labels, unlabeled partition 0.")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
