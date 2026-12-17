from pathlib import Path
import sys,time,shutil,hashlib,json
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1354_dec17'
worker=P/'scripts/check_ed_v1354.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>105*2**30+9*2**20
files={str(p):sha(p)for p in [worker,Path(__file__).resolve()]+[P/k for k in ["scripts/owned_pre_ed_v788.py","scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","research/artifacts/ed_v900_dec17/keys.json","research/artifacts/ed_v900_dec17/split.npz","research/artifacts/ed_v898_dec17/semcor.zip","research/artifacts/ed_v923_dec17/positions.npy","research/artifacts/ed_v923_dec17/train_audit.json","research/artifacts/ed_v923_dec17/schedule.npz","research/artifacts/ed_v1100_dec17/fit_audit.npz","research/artifacts/ed_v1100_dec17/fit.npz","research/artifacts/ed_v1096_dec17/model.npz"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=2,solve_cap=0,output_mib=9,updates=0,deadline_seconds=120,task="V1354. Reconstruct training document boundaries and restrict triplets to identical grammar, root, coarse class and form, preserving withheld families.")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
