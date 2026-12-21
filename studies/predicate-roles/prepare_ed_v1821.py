from pathlib import Path
import sys,time,shutil,hashlib,json
from memory_ed_v1799 import Watch
from owner_ed_v1799 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1821_dec17'
worker=P/'scripts/check_ed_v1821.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>82*2**30+512*2**20+6*2**20
files={str(p):sha(p)for p in [worker,Path(__file__).resolve()]+[P/k for k in ["scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","research/artifacts/ed_v1528_dec17/vectors.npz","research/artifacts/ed_v1794_dec17/words0.npz","research/artifacts/ed_v1790_dec17/prior.npz","research/artifacts/ed_v1794_dec17/geometry0.npz","research/artifacts/ed_v1794_dec17/decisions0.npz","scripts/memory_ed_v1799.py","scripts/owner_ed_v1799.py"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=14,solve_cap=0,output_mib=6,updates=0,cpu_small=True,protected_free_gib=80,extra_mib=2560,deadline_seconds=120,task="V1821. Reconstruct the actual winning sense-word edge and enforce reading consistency")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
