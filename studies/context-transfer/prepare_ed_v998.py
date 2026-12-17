import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v998_dec17'
worker=P/'scripts/check_ed_v998.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/contexts_ed_v998.py',P/'scripts/grammar_ed_v966.py']}
for path,d in [["research/artifacts/ed_v898_dec17/semcor.zip","126fa2e829ab63edd5b3fd9de45ef1d60d6880e01e25abc55b5ac7918a824655"],["research/artifacts/ed_v898_dec17/wordnet31.zip","2a9e7da7d0c17ad875e4171a4d28ae17ab6969c7d67f1cf0f59d65c66d0fdd37"],["research/artifacts/ed_v942_dec17/translation.json","f21d86173cee4fb0fdd32579812e97b89d1a1a1e268bc494d9aa4d7f65549e67"],["research/artifacts/ed_v942_dec17/definition.npz","a2c928a0798a4d36856cb001efff21e0d1fc7c465ac9df3355a4800e1b914cc8"],["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v900_dec17/split.npz","407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23"],["research/artifacts/ed_v980_dec17/train.npz","b3e72c87ffeefad2799b1542e559c176fb23d2d61bb88e18378b7f30af4d6322"],["research/artifacts/ed_v993_dec17/lesson_inputs.json","b357f6102f8df984df704fd383b989f464082c3feb2a6c616af41b81d0ac26fc"],["research/artifacts/ed_v993_dec17/lesson_labels.json","4ed9a278dadcf5097b4e0013c5af32ba547e39faf353198916544fccf9e6c888"],["research/artifacts/ed_v981_dec17/memory95.npz","9fc855aab3879183560ed66b5969424d1d7b3912bec0e48412be4b70f9167357"],["research/artifacts/ed_v997_dec17/bank0.npz","d958cb6ec05b0f168dd00cf883040bf6a8940accba614c1d53e6fa552c2383c5"],["research/artifacts/ed_v997_dec17/bank256.npz","9fab85e47f22cf244d57659c7b04455a90446d8455ae8adedcae8275e81b0d8b"],["research/artifacts/ed_v997_dec17/bank2489.npz","bf5c8e8e2bfc352e2e5a3c4b0dff3acf1bcfb9aeacb53231f2af6238d69fb071"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Transfer from one numerical word basis per checkpoint. Fit context prototypes from 386143 eligible English annotations and 0/2/8 authored lessons, with same count incorrect controls. No eval.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])