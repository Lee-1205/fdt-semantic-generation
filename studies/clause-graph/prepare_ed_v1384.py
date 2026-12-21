from pathlib import Path
import sys,time,shutil,hashlib,json
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1384_dec17'
worker=P/'scripts/check_ed_v1384.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>105*2**30+24*2**20
files={str(p):sha(p)for p in [worker,Path(__file__).resolve()]+[P/k for k in ["scripts/owned_pre_ed_v788.py","scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","scripts/change_ed_v1263.py","scripts/edges_ed_v1254.py","scripts/metric_ed_v1231.py","scripts/product_ed_v1232.py","scripts/share_ed_v1240.py","scripts/compare_ed_v1242.py","scripts/contrast_ed_v1245.py","research/artifacts/ed_v1231_dec17/basis.npz","research/artifacts/ed_v1232_dec17/matrix.npz","research/artifacts/ed_v1242_dec17/read.npz","research/artifacts/ed_v1248_dec17/model.npz","research/artifacts/ed_v1254_dec17/edges.npz","research/artifacts/ed_v1262_dec17/change.npz","scripts/read_ed_v1147.py","scripts/project_ed_v1136.py","scripts/realize_ed_v1137.py","scripts/order_ed_v1155.py","scripts/packet_ed_v1150.py","scripts/lexical_ed_v1166.py","scripts/pool_ed_v1139.py","scripts/residual_ed_v1165.py","scripts/components_ed_v1096.py","scripts/spelling_ed_v1120.py","scripts/morph_ed_v1094.py","scripts/event_ed_v1115.py","scripts/read_ed_v1102.py","scripts/model_ed_v1146.py","scripts/grammar_ed_v1187.py","scripts/argument_ed_v1175.py","scripts/combine_ed_v1097.py","scripts/unseen_ed_v1185.py","scripts/constrain_ed_v1192.py","scripts/evidence_ed_v1204.py","scripts/valency_ed_v1209.py","scripts/semantic_ed_v1219.py","research/artifacts/ed_v1094_dec17/grammar.json","research/artifacts/ed_v1096_dec17/model.npz","research/artifacts/ed_v1096_dec17/roots.json","research/artifacts/ed_v1113_dec17/bank.npz","research/artifacts/ed_v1140_dec17/pool.npz","research/artifacts/ed_v1365_dec17/source.json","research/artifacts/ed_v1377_dec17/fresh_routing.npz","research/artifacts/ed_v1377_dec17/fresh_trusted_audit.npz","scripts/signed_ed_v1107.py"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=80,solve_cap=0,output_mib=24,updates=0,deadline_seconds=120,task="V1384. Isolate attached versus remote changes with identical base forms and predicted morphology, frozen context and hypernym probe.")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
