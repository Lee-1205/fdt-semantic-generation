import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1163_dec17'
worker=P/'scripts/check_ed_v1163.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists() and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/components_ed_v1096.py']}
for path,d in [["research/artifacts/ed_v1096_dec17/roots.json", "ee33e8988582ea7399bf54e7073b9b492fe5837fd6191d61ad001abb79eb191d"], ["research/artifacts/ed_v1096_dec17/model.npz", "d1febf974b658b25b3092c1e06b3f62772a7adafb9e5139b4c7a38deefcd9e94"], ["research/artifacts/ed_v1114_dec17/vocab.json", "c67e364fe1a3cedf6255a27e5886db785d733710f71fc101f71963900ab39062"], ["research/artifacts/ed_v900_dec17/keys.json", "92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"], ["research/artifacts/ed_v1092_dec17/shared.npz", "b9162a143f7afce3ad59400533f0064c6cd333c7d1dde6f9a543aaf54ecb2eb8"], ["research/artifacts/ed_v997_dec17/bank2489.npz", "bf5c8e8e2bfc352e2e5a3c4b0dff3acf1bcfb9aeacb53231f2af6238d69fb071"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=6,solve_cap=2,updates=0,deadline_seconds=120,task="Learn cross-space realization by two solves including reverse verification. Score pretraining output weights for disjoint roots. Evaluate six projections. No evaluation sentences, synonyms, new classes or transferred IDs.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
