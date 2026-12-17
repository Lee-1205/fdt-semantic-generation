import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v957_dec17'
worker=P/'scripts/check_ed_v957.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v956_dec17/full.npz","d2759864ef4a5d740440be01459dab27bd19e65b221c77bcd896d533e7b18903"],["research/artifacts/ed_v956_dec17/scoped.npz","ea9158582b4e5202432f7fa341adbfa3af43aff9fe068eefc1754427919e353b"],["research/artifacts/ed_v956_dec17/random.npz","3e62de7395a0ba23f066f8ba5706f69f80d8bf67cdb9baed4b60e30ac763d8f5"],["research/artifacts/ed_v954_dec17/labels.json","a4c0f68d5651139f831ed8b3f3cb8893ffa9710f2156df97918ff4c5d5695ea2"],["research/artifacts/ed_v954_dec17/sentences.json","740173c7b8b9dad0e50a5df34bdd2f491e4aa63181e088ced7e2d529caef662d"],["research/artifacts/ed_v900_dec17/split.npz","407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23"],["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v942_dec17/translation.json","f21d86173cee4fb0fdd32579812e97b89d1a1a1e268bc494d9aa4d7f65549e67"],["research/artifacts/ed_v898_dec17/wordnet31.zip","2a9e7da7d0c17ad875e4171a4d28ae17ab6969c7d67f1cf0f59d65c66d0fdd37"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Whole/grammar/random for 12 other nouns x two phrasings x four connectors x order. Evaluate unconstrained sense top choice and strict joint hits.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])