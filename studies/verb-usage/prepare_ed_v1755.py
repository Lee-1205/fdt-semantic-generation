from pathlib import Path
import sys,time,shutil,hashlib,json
from memory_ed_v1637 import Watch
from owner_ed_v1637 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1755_dec17'
worker=P/'scripts/check_ed_v1755.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>82*2**30+512*2**20+5*2**20
files={str(p):sha(p)for p in [worker,Path(__file__).resolve()]+[P/k for k in ["scripts/usage_ed_v1754.py","scripts/components_ed_v1096.py","research/artifacts/ed_v1752_dec17/observations.npz","research/artifacts/ed_v1753_dec17/observations.npz","research/artifacts/ed_v1752_dec17/answers.npz","research/artifacts/ed_v1752_dec17/bank.npz","research/artifacts/ed_v1754_dec17/joint.npz","research/artifacts/ed_v1754_dec17/context.npz","research/artifacts/ed_v1754_dec17/no_c.npz","research/artifacts/ed_v1754_dec17/mark.npz","research/artifacts/ed_v1754_dec17/flanks.npz","research/artifacts/ed_v1754_dec17/sum_only.npz","scripts/memory_ed_v1637.py","scripts/owner_ed_v1637.py"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=370,solve_cap=0,output_mib=5,updates=0,cpu_small=True,protected_free_gib=80,extra_mib=2560,deadline_seconds=120,task="V1755. Map induced usages to training-only meanings, then compare to one centroid per meaning and permutations")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
