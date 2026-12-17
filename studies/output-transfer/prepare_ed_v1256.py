from pathlib import Path
import sys,time,shutil,hashlib,json
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1256_dec17'
worker=P/'scripts/check_ed_v1256.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>110*2**30
files={str(p):sha(p)for p in [worker]+[P/k for k in ["scripts/owned_pre_ed_v788.py","scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","scripts/metric_ed_v1231.py","scripts/product_ed_v1232.py","scripts/share_ed_v1240.py","scripts/compare_ed_v1242.py","scripts/contrast_ed_v1245.py","scripts/apply_ed_v1249.py","research/artifacts/ed_v1100_dec17/fit_audit.npz","research/artifacts/ed_v1100_dec17/dev_audit.npz","research/artifacts/ed_v1101_dec17/targets.npz","research/artifacts/ed_v1104_dec17/score.npz","research/artifacts/ed_v1105_dec17/diagnostic.npz","research/artifacts/ed_v1107_dec17/dev.npz","research/artifacts/ed_v1231_dec17/basis.npz","research/artifacts/ed_v1232_dec17/matrix.npz","research/artifacts/ed_v1242_dec17/read.npz","research/artifacts/ed_v1248_dec17/model.npz","research/artifacts/ed_v1250_dec17/pred.npz","research/artifacts/ed_v1251_dec17/pred.npz","research/artifacts/ed_v1252_dec17/pred.npz","research/artifacts/ed_v1255_dec17/pred.npz"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=16,solve_cap=0,updates=0,deadline_seconds=120,task="V1256. Rank all English outputs on the previously defined 4264 positions after verifying the top predictions. Audit full context exchange.")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
