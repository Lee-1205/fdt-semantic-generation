from pathlib import Path
import sys,time,shutil,hashlib,json
from memory_ed_v1637 import Watch
from owner_ed_v1637 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1773_dec17'
worker=P/'scripts/check_ed_v1773.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>82*2**30+512*2**20+5*2**20
files={str(p):sha(p)for p in [worker,Path(__file__).resolve()]+[P/k for k in ["scripts/context_verb_ed_v1752.py","scripts/components_ed_v1096.py","research/artifacts/ed_v1752_dec17/bank.npz","research/artifacts/ed_v1100_dec17/dev.npz","research/artifacts/ed_v1355_dec17/boundaries.npz","research/artifacts/ed_v1113_dec17/bank.npz","scripts/memory_ed_v1637.py","scripts/owner_ed_v1637.py","scripts/usage_ed_v1754.py","research/artifacts/ed_v1752_dec17/observations.npz","research/artifacts/ed_v1753_dec17/observations.npz","research/artifacts/ed_v1752_dec17/answers.npz","research/artifacts/ed_v1752_dec17/scoring.npz","research/artifacts/ed_v1753_dec17/sites.npz","research/artifacts/ed_v1100_dec17/fit.npz","research/artifacts/ed_v1354_dec17/boundaries.npz","scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=950,solve_cap=0,output_mib=5,updates=0,cpu_small=True,protected_free_gib=80,extra_mib=2560,deadline_seconds=120,task="V1773. Direct fuzzy coordinates versus a 96-dimensional projection on natural text")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
