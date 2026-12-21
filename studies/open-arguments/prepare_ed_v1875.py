from pathlib import Path
import sys,time,shutil,hashlib,json
from memory_ed_v1799 import Watch
from owner_ed_v1799 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1875_dec17'
worker=P/'scripts/check_ed_v1875.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>82*2**30+512*2**20+88*2**20
files={str(p):sha(p)for p in [worker,Path(__file__).resolve()]+[P/k for k in ["scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","scripts/components_ed_v1096.py","scripts/read_ed_v1102.py","scripts/event_ed_v1115.py","scripts/connective_ed_v1369.py","research/artifacts/ed_v1113_dec17/bank.npz","research/artifacts/ed_v1144_dec17/classes.json","research/artifacts/ed_v1094_dec17/grammar.json","scripts/clause_ed_v1421.py","scripts/link_ed_v1463.py","research/artifacts/ed_v1096_dec17/roots.json","research/artifacts/ed_v1165_dec17/codes.npz","scripts/pool_ed_v1139.py","scripts/lexical_ed_v1166.py","scripts/morph_ed_v1094.py","scripts/residual_ed_v1165.py","scripts/fields_ed_v1479.py","scripts/ditransitive_ed_v1484.py","scripts/model_ed_v1146.py","scripts/web_ed_v1113.py","scripts/combine_ed_v1097.py","scripts/parenthesis_ed_v1494.py","scripts/detail_ed_v1507.py","research/artifacts/ed_v1477_dec17/temporal.json","research/artifacts/ed_v1481_dec17/evidence.npz","research/artifacts/ed_v1317_dec17/map.json","scripts/grammar_ed_v1513.py","runs/ed_v1146_dec17/tree_1932.pt","research/artifacts/ed_v1096_dec17/model.npz","research/artifacts/ed_v1528_dec17/vectors.npz","scripts/joint_ed_v1612.py","scripts/frame_ed_v1602.py","scripts/memory_ed_v1799.py","scripts/owner_ed_v1799.py","scripts/form_ed_v1831.py","scripts/nominal_ed_v1835.py","research/artifacts/ed_v1831_dec17/encoder.npz","research/artifacts/ed_v1835_dec17/weights.npz","scripts/constraints_ed_v1846.py","research/artifacts/ed_v1874_dec17/source.json","research/artifacts/ed_v1831_dec17/decoder.npz"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=130,solve_cap=0,output_mib=88,updates=0,cpu_small=True,protected_free_gib=80,extra_mib=2560,deadline_seconds=120,task="V1875. Natural sentences, no role labels. Fixed form and contextual parameters")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
