from pathlib import Path
import sys,time,shutil,hashlib,json
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1415_dec17'
worker=P/'scripts/check_ed_v1415.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>105*2**30+16*2**20
files={str(p):sha(p)for p in [worker,Path(__file__).resolve()]+[P/k for k in ["scripts/owned_pre_ed_v788.py","scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","research/artifacts/ed_v1144_dec17/classes.json","research/artifacts/ed_v1094_dec17/grammar.json","research/artifacts/ed_v1096_dec17/roots.json","research/artifacts/ed_v1113_dec17/bank.npz","research/artifacts/ed_v1165_dec17/codes.npz","scripts/residual_ed_v1165.py","scripts/components_ed_v1096.py","scripts/morph_ed_v1094.py","research/artifacts/ed_v1408_dec17/fit.json","research/artifacts/ed_v1408_dec17/axis.npz","research/artifacts/ed_v1093_dec17/dev_words.json","research/artifacts/ed_v1121_dec17/words.json","research/artifacts/ed_v1403_dec17/dev_audit.npz","research/artifacts/ed_v1403_dec17/dev_semantic.npz","research/artifacts/ed_v1397_dec17/dev_trusted_audit.npz","research/artifacts/ed_v1397_dec17/dev_routing.npz","research/artifacts/ed_v1403_dec17/transfer_audit.npz","research/artifacts/ed_v1403_dec17/transfer_semantic.npz","research/artifacts/ed_v1397_dec17/transfer_trusted_audit.npz","research/artifacts/ed_v1397_dec17/transfer_routing.npz","scripts/scope_ed_v1415.py","research/artifacts/ed_v1411_dec17/source.json","research/artifacts/ed_v1412_dec17/scope_trusted_audit.npz","research/artifacts/ed_v1412_dec17/scope_routing.npz","research/artifacts/ed_v1412_dec17/scope_semantic.npz"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=6,solve_cap=0,output_mib=16,updates=0,deadline_seconds=120,task="V1415. Separate construction scope, participant and particle from base attachment. Apply on development rows without labels.")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']