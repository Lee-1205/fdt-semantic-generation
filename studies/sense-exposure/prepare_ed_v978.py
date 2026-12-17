import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v978_dec17'
worker=P/'scripts/check_ed_v978.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/exclusion_ed_v978.py']}
for path,d in [["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v900_dec17/split.npz","407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23"],["research/artifacts/ed_v951_dec17/sentences.json","d98bd4627d601419e9ebad634887393c51dda34b12accff50f94e58fe8c54da5"],["research/artifacts/ed_v954_dec17/sentences.json","740173c7b8b9dad0e50a5df34bdd2f491e4aa63181e088ced7e2d529caef662d"],["research/artifacts/ed_v958_dec17/sentences.json","b9a0977a2b2cb451a837446f98a040e51f7457951cfa11a9923992c794c49e46"],["research/artifacts/ed_v972_dec17/sentences.json","b2b64fd633df8c7703f8ea582e6c52b46e7663515e11e381e10b3957ab8ff819"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Compile only negative masks from pre-existing evaluation texts. Preserve exact, 5-grams and authored 3-grams.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])