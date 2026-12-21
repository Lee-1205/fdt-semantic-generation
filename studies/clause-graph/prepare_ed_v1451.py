from pathlib import Path
import sys,time,shutil,hashlib,json
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1451_dec17'
worker=P/'scripts/check_ed_v1451.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>105*2**30+5*2**20
files={str(p):sha(p)for p in [worker,Path(__file__).resolve()]+[P/k for k in ["scripts/owned_pre_ed_v788.py","scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","research/artifacts/ed_v1093_dec17/train_words.json","research/artifacts/ed_v1199_dec17/fit_source.json","research/artifacts/ed_v1093_dec17/dev_words.json","research/artifacts/ed_v1121_dec17/words.json","research/artifacts/ed_v1096_dec17/roots.json","research/artifacts/ed_v1157_dec17/source.json","research/artifacts/ed_v1170_dec17/source.json","research/artifacts/ed_v1178_dec17/source.json","research/artifacts/ed_v1186_dec17/source.json","research/artifacts/ed_v1195_dec17/source.json","research/artifacts/ed_v1199_dec17/source.json","research/artifacts/ed_v1211_dec17/source.json","research/artifacts/ed_v1216_dec17/source.json","research/artifacts/ed_v1266_dec17/source.json","research/artifacts/ed_v1272_dec17/source.json","research/artifacts/ed_v1279_dec17/source.json","research/artifacts/ed_v1286_dec17/source.json","research/artifacts/ed_v1291_dec17/source.json","research/artifacts/ed_v1296_dec17/source.json","research/artifacts/ed_v1300_dec17/source.json","research/artifacts/ed_v1303_dec17/source.json","research/artifacts/ed_v1308_dec17/source.json","research/artifacts/ed_v1311_dec17/source.json","research/artifacts/ed_v1322_dec17/source.json","research/artifacts/ed_v1330_dec17/source.json","research/artifacts/ed_v1333_dec17/source.json","research/artifacts/ed_v1338_dec17/source.json","research/artifacts/ed_v1365_dec17/source.json","research/artifacts/ed_v1381_dec17/source.json","research/artifacts/ed_v1389_dec17/source.json","research/artifacts/ed_v1411_dec17/source.json","research/artifacts/ed_v1420_dec17/source.json","research/artifacts/ed_v1424_dec17/source.json","scripts/check_ed_v1432.py","scripts/clause_ed_v1433.py","scripts/check_ed_v1433.py","research/artifacts/ed_v1434_dec17/source.json","scripts/check_ed_v1441.py","scripts/check_ed_v1442.py","research/artifacts/ed_v1443_dec17/source.json","scripts/check_ed_v1449.py","scripts/check_ed_v1450.py","scripts/clause_ed_v1450.py"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=2,solve_cap=0,output_mib=5,updates=0,deadline_seconds=120,task="V1451. Locked naturalistic nominal transfer and qualifier challenge.")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
