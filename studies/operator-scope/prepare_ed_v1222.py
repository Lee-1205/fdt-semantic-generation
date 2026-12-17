from pathlib import Path
import sys,time,shutil,hashlib,json
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1222_dec17'
worker=P/'scripts/check_ed_v1222.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>110*2**30
files={str(p):sha(p)for p in [worker]+[P/k for k in ["scripts/owned_pre_ed_v788.py","scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","scripts/components_ed_v1096.py","scripts/residual_ed_v1165.py","research/artifacts/ed_v900_dec17/keys.json","research/artifacts/ed_v1096_dec17/model.npz","research/artifacts/ed_v1096_dec17/roots.json","research/artifacts/ed_v1114_dec17/vocab.json","research/artifacts/ed_v1163_dec17/projection.npz","research/artifacts/ed_v1165_dec17/maps.npz","research/artifacts/ed_v1165_dec17/codes.npz"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=12,solve_cap=2,updates=0,deadline_seconds=120,task="V1222. V1222. Learn a common output map on the original 5221 roots. Independent root families combine output weights before scoring. No evaluation sentences or new anchors.")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
