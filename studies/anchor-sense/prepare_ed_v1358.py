from pathlib import Path
import sys,time,shutil,hashlib,json
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1358_dec17'
worker=P/'scripts/check_ed_v1358.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>105*2**30+34*2**20
files={str(p):sha(p)for p in [worker,Path(__file__).resolve()]+[P/k for k in ["scripts/owned_pre_ed_v788.py","scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","scripts/radius_ed_v1356.py","scripts/read_ed_v1102.py","scripts/signed_ed_v1107.py","scripts/metric_ed_v1231.py","scripts/product_ed_v1232.py","research/artifacts/ed_v1101_dec17/targets.npz","research/artifacts/ed_v1107_dec17/fit.npz","research/artifacts/ed_v1356_dec17/encoded.npz","research/artifacts/ed_v1357_dec17/metric.npz"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=12,solve_cap=4,output_mib=34,updates=0,deadline_seconds=120,task="V1358. Fit independent 1662-way English lexical readers with identical bases, widths and ridge strength. No development words.")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
