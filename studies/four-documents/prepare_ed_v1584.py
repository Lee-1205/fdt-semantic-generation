from pathlib import Path
import sys,time,shutil,hashlib,json
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1584_dec17'
worker=P/'scripts/check_ed_v1584.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>102*2**30+512*2**20+4*2**20
files={str(p):sha(p)for p in [worker,Path(__file__).resolve()]+[P/k for k in ["scripts/owned_pre_ed_v788.py","scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","scripts/components_ed_v1096.py","scripts/read_ed_v1102.py","scripts/event_ed_v1115.py","scripts/connective_ed_v1369.py","scripts/clause_ed_v1421.py","scripts/fields_ed_v1479.py","scripts/realize_ed_v1472.py","scripts/ditransitive_ed_v1484.py","scripts/link_ed_v1463.py","scripts/check_ed_v1497.py","scripts/check_ed_v1498.py","scripts/check_ed_v1499.py","scripts/parenthesis_ed_v1494.py","scripts/graph_read_ed_v1495.py","research/artifacts/ed_v1096_dec17/roots.json","research/artifacts/ed_v946c_dec17/choice.npz","research/artifacts/ed_v1104_dec17/score.npz","research/artifacts/ed_v1355_dec17/boundaries.npz","research/artifacts/ed_v1354_dec17/boundaries.npz","research/artifacts/ed_v900_dec17/scoring.json","research/artifacts/ed_v1100_dec17/dev_audit.npz","research/artifacts/ed_v1100_dec17/dev.npz","research/artifacts/ed_v1354_dec17/audit.npz","research/artifacts/ed_v1100_dec17/fit_audit.npz","research/artifacts/ed_v1101_dec17/targets.npz"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=90,solve_cap=0,output_mib=4,updates=0,cpu_small=True,protected_free_gib=100,extra_mib=2560,deadline_seconds=120,task="V1584. Preselect four-document contrasts, with no context channel, predictions or calibration results.")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
