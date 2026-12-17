import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v953b_dec17'
worker=P/'scripts/check_ed_v953b.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v952_dec17/full.npz","2eadd13f62d1b3ec48f5c62c83d1d5c9c742e97efae78e80697b779358f04637"],["research/artifacts/ed_v952_dec17/scoped.npz","2913e07d1611fb9effa241b4f860d352fafa51332ae1eb0c19c851810d2882fb"],["research/artifacts/ed_v951_dec17/labels.json","33c5ab346e7ef2c73c6d397bdfa09b37e0776e2befa6533637ddfd0e828f4d50"],["research/artifacts/ed_v951_dec17/sentences.json","d98bd4627d601419e9ebad634887393c51dda34b12accff50f94e58fe8c54da5"],["research/artifacts/ed_v900_dec17/split.npz","407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23"],["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v942_dec17/translation.json","f21d86173cee4fb0fdd32579812e97b89d1a1a1e268bc494d9aa4d7f65549e67"],["research/artifacts/ed_v898_dec17/wordnet31.zip","2a9e7da7d0c17ad875e4171a4d28ae17ab6969c7d67f1cf0f59d65c66d0fdd37"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Keep court and ring as within-class fine distinctions. Same coarse label yields a tie on paired coarse comparisons. No test replacement.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])