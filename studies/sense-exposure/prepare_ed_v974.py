import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v974_dec17'
worker=P/'scripts/check_ed_v974.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v972_dec17/sentences.json","b2b64fd633df8c7703f8ea582e6c52b46e7663515e11e381e10b3957ab8ff819"],["research/artifacts/ed_v972_dec17/labels.json","a0b2c3a17c1450786c1f951fd11dc9ad6b50e8a8a386e45317f734ba1bf24bb2"],["research/artifacts/ed_v972_dec17/design.json","a70f7e547b89a2eb1b4cec1b83863b716db384453dc0856036c6a225807b3edf"],["research/artifacts/ed_v973_dec17/scoped.npz","567ca198f255352fbb5f9c5f881fd10999cb2b4f30f342bcd3c9f2c9fde65750"],["research/artifacts/ed_v973_dec17/scores.npz","6bf438af10c1699d7a65e16b9d65b3f59ec60c10ee8b3169bd513bea02c3da86"],["research/artifacts/ed_v900_dec17/split.npz","407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23"],["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v942_dec17/translation.json","f21d86173cee4fb0fdd32579812e97b89d1a1a1e268bc494d9aa4d7f65549e67"],["research/artifacts/ed_v898_dec17/wordnet31.zip","2a9e7da7d0c17ad875e4171a4d28ae17ab6969c7d67f1cf0f59d65c66d0fdd37"],["research/artifacts/ed_v966_dec17/model.npz","3aa3437c3eaf0bcc02161cc2576d9b9b4307248e48db66f2cc112e2b67f049e4"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Post-hoc paired all-choice audit for 18 other words; fixed intended senses. No parametric model calls.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])