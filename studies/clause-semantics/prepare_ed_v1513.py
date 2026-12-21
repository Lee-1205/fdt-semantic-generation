from pathlib import Path
import sys,time,shutil,hashlib,json
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1513_dec17'
worker=P/'scripts/check_ed_v1513.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>105*2**30+26*2**20
files={str(p):sha(p)for p in [worker,Path(__file__).resolve()]+[P/k for k in ["scripts/owned_pre_ed_v788.py","scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","scripts/components_ed_v1096.py","scripts/read_ed_v1102.py","scripts/event_ed_v1115.py","scripts/connective_ed_v1369.py","research/artifacts/ed_v1113_dec17/bank.npz","research/artifacts/ed_v1144_dec17/classes.json","research/artifacts/ed_v1094_dec17/grammar.json","scripts/clause_ed_v1421.py","scripts/link_ed_v1463.py","research/artifacts/ed_v1096_dec17/roots.json","research/artifacts/ed_v1165_dec17/codes.npz","scripts/pool_ed_v1139.py","scripts/lexical_ed_v1166.py","scripts/morph_ed_v1094.py","scripts/residual_ed_v1165.py","scripts/fields_ed_v1479.py","scripts/ditransitive_ed_v1484.py","scripts/model_ed_v1146.py","scripts/web_ed_v1113.py","scripts/combine_ed_v1097.py","scripts/parenthesis_ed_v1494.py","scripts/detail_ed_v1507.py","research/artifacts/ed_v1140_dec17/keys.json","research/artifacts/ed_v1506_dec17/fit.npz","research/artifacts/ed_v1506_dec17/ops.json","research/artifacts/ed_v1477_dec17/temporal.json","research/artifacts/ed_v1481_dec17/evidence.npz","research/artifacts/ed_v1317_dec17/map.json","research/artifacts/ed_v1509_dec17/source.json","research/artifacts/ed_v1510_dec17/source.npz","research/artifacts/ed_v1510_dec17/source_links.npz","research/artifacts/ed_v1509_dec17/contrast.json","research/artifacts/ed_v1510_dec17/contrast.npz","research/artifacts/ed_v1510_dec17/contrast_links.npz","research/artifacts/ed_v1462_dec17/dev.npz","research/artifacts/ed_v1462_dec17/transfer.npz","research/artifacts/ed_v1464_dec17/full.npz","research/artifacts/ed_v1093_dec17/dev_words.json","research/artifacts/ed_v1121_dec17/words.json","research/artifacts/ed_v1458_dec17/source.json","scripts/grammar_ed_v1513.py","research/artifacts/ed_v1465_dec17/dev.npz","research/artifacts/ed_v1465_dec17/transfer.npz","research/artifacts/ed_v1465_dec17/probe.npz"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=15,solve_cap=0,output_mib=26,updates=0,deadline_seconds=120,task="V1513. Test constituent closure and temporal agreement separately from polarity with frozen parser.")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
