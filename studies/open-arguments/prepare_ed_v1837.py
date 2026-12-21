from pathlib import Path
import sys,time,shutil,hashlib,json
from memory_ed_v1799 import Watch
from owner_ed_v1799 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1837_dec17'
worker=P/'scripts/check_ed_v1837.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>82*2**30+512*2**20+4*2**20
files={str(p):sha(p)for p in [worker,Path(__file__).resolve()]+[P/k for k in ["scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","scripts/memory_ed_v1799.py","scripts/owner_ed_v1799.py","scripts/nominal_ed_v1835.py","research/artifacts/ed_v1835_dec17/weights.npz","research/artifacts/ed_v1814_dec17/states.npz","research/artifacts/ed_v1832_dec17/words1813.npz","research/artifacts/ed_v1824_dec17/states.npz","research/artifacts/ed_v1832_dec17/words1827.npz"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=6,solve_cap=0,output_mib=4,updates=0,cpu_small=True,protected_free_gib=80,extra_mib=2560,deadline_seconds=120,task="V1837. Context votes on anonymous event panels")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
