from pathlib import Path
import sys,time,shutil,hashlib,json
from memory_ed_v1637 import Watch
from owner_ed_v1637 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1682_dec17'
worker=P/'scripts/check_ed_v1682.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>82*2**30+512*2**20+90*2**20
files={str(p):sha(p)for p in [worker,Path(__file__).resolve()]+[P/k for k in ["scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","scripts/read_ed_v1102.py","scripts/signed_ed_v1107.py","scripts/calibrate_ed_v1576.py","scripts/range_ed_v1642.py","research/artifacts/ed_v1113_dec17/bank.npz","research/artifacts/ed_v1642_dec17/readout.npz","research/artifacts/ed_v1571_dec17/bank.npz","research/artifacts/ed_v1589_dec17/prototype.npz","research/artifacts/ed_v1594_dec17/compiled.npz","research/artifacts/ed_v1671_dec17/memory.npz","research/artifacts/ed_v1671_dec17/subjects.npz","research/artifacts/ed_v1672_dec17/packet.npz","research/artifacts/ed_v1672_dec17/inspect.npz","scripts/role_ed_v1661.py","scripts/gate_ed_v1680.py","research/artifacts/ed_v1671_dec17/all.npz","research/artifacts/ed_v1680_dec17/fit.npz","research/artifacts/ed_v1144_dec17/classes.json","scripts/link_ed_v1463.py","scripts/memory_ed_v1637.py","scripts/owner_ed_v1637.py"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=120,solve_cap=0,output_mib=90,updates=0,cpu_small=True,protected_free_gib=80,extra_mib=2560,deadline_seconds=120,task="V1682. Use the train-only calibrated speaker readout on previously measured English document episodes.")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
