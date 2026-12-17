import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v946c_dec17'
worker=P/'scripts/check_ed_v946c.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v900_dec17/split.npz","407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23"],["research/artifacts/ed_v900_dec17/scoring.json","9e9a3754e86756d3585446983f0a60358db9fa417ead363c87311c58f73b6361"],["research/artifacts/ed_v898_dec17/semcor.zip","126fa2e829ab63edd5b3fd9de45ef1d60d6880e01e25abc55b5ac7918a824655"],["research/artifacts/ed_v915b_dec17/contrasts.npz","cf720f4c8842a0b61bd1fb670214267f86398e376a0424109bbad38c77b0bb00"],["research/artifacts/ed_v934_dec17/margins.npz","fd83126256baa6716410deb32a3c34eb34188374e6b9728eb829814f03462cac"],["research/artifacts/ed_v942_dec17/definition.npz","a2c928a0798a4d36856cb001efff21e0d1fc7c465ac9df3355a4800e1b914cc8"],["research/artifacts/ed_v942_dec17/translation.json","f21d86173cee4fb0fdd32579812e97b89d1a1a1e268bc494d9aa4d7f65549e67"],["research/artifacts/ed_v943_dec17/evidence.npz","19ac5d074100e75a84a351068aa7b3ff424de0f6a1d87ab8c89dee2a4b293db9"],["research/artifacts/ed_v944_dec17/usage.npz","d63b9eb047e62cf34dc65196abff7d842eb8228b18fcda74e88b67a136a6a484"],["research/artifacts/ed_v944_dec17/audit.json","1570f0819cd9fc3c594cb49e9815403e556a66f14d623e1258500d08a7717935"],["research/artifacts/ed_v945_dec17/predictions.npz","f70113a0eb956e27e8f234a70bb20506ba935c4f06d4de92057045221662646a"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Check expanded definition inventory against runtime ext per site, OOV included. Score all sealed probabilities with contrasts and bootstrap.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])