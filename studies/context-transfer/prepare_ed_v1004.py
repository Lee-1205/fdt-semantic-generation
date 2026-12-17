import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1004_dec17'
worker=P/'scripts/check_ed_v1004.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/exclusion_ed_v978.py']}
for path,d in [["research/artifacts/ed_v1001_dec17/1451.txt","533d60af89b54bb1b189802a254bbde740d1635e2a7ce454200780f2bc4957fe"],["research/artifacts/ed_v1001_dec17/33255.txt","e400dcc3b401917ef81f918ca6c16c786d14114da1be45fd65d82303b97a7dd9"],["research/artifacts/ed_v1001_dec17/10908.txt","7390a573f866be4ff3ffc975dbb2cb77d178899910b8c925dcefbb82eae63404"],["research/artifacts/ed_v1001_dec17/65061.txt","d2718031e98e4f4bc2237353a47ad7e2885aadec01a0b19a057f563ad3c6bbe1"],["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v978_dec17/avoid.json","6bc93abdcc7475fa9cca85f8d63e02483a93d558e78c137793d067f6aa54ef81"],["research/artifacts/ed_v1002_dec17/inputs.json","7e11b19889425149c74c96d77222b4b6bfbfdf4b34008c5e44eb9c0c966a01f3"],["research/artifacts/ed_v993_dec17/test_inputs.json","15026d708dd672c67efa269d6d5f04ab452fae9e70794f4c0b923444508a341e"],["research/artifacts/ed_v993_dec17/lesson_inputs.json","b357f6102f8df984df704fd383b989f464082c3feb2a6c616af41b81d0ac26fc"],["research/artifacts/ed_v979_dec17/rows.npz","acc6ad560a96e3e0499133058e6e8e3096d5051b6607e20d6927cf92baefae45"],["research/artifacts/ed_v980_dec17/train.npz","b3e72c87ffeefad2799b1542e559c176fb23d2d61bb88e18378b7f30af4d6322"],["research/artifacts/ed_v900_dec17/split.npz","407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Local domain word counts for four public English works. Exclude known overlaps, keep attribution. Frozen target-free source features only.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])