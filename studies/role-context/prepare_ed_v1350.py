from pathlib import Path
import sys,time,shutil,hashlib,json
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1350_dec17'
worker=P/'scripts/check_ed_v1350.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>108*2**30+18*2**20
files={str(p):sha(p)for p in [worker,Path(__file__).resolve()]+[P/k for k in ["scripts/owned_pre_ed_v788.py","scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","scripts/residual_ed_v1165.py","scripts/components_ed_v1096.py","research/artifacts/ed_v1096_dec17/model.npz","research/artifacts/ed_v1096_dec17/roots.json","research/artifacts/ed_v900_dec17/keys.json","research/artifacts/ed_v900_dec17/split.npz","research/artifacts/ed_v1165_dec17/codes.npz","research/artifacts/ed_v915b_dec17/contrasts.npz","research/artifacts/ed_v946c_dec17/choice.npz","research/artifacts/ed_v1100_dec17/dev.npz","research/artifacts/ed_v1100_dec17/dev_audit.npz"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=14,solve_cap=0,output_mib=18,updates=0,deadline_seconds=120,task="V1350. Measure semantic distinctions in the 24 selected addresses vs projected values on matched families and cross-document lexical contrasts. No fitting.")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
