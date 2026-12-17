import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1084_dec17'
worker=P/'scripts/check_ed_v1084.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v942_dec17/translation.json","f21d86173cee4fb0fdd32579812e97b89d1a1a1e268bc494d9aa4d7f65549e67"],["research/artifacts/ed_v993_dec17/lesson_inputs.json","b357f6102f8df984df704fd383b989f464082c3feb2a6c616af41b81d0ac26fc"],["research/artifacts/ed_v993_dec17/lesson_labels.json","4ed9a278dadcf5097b4e0013c5af32ba547e39faf353198916544fccf9e6c888"],["research/artifacts/ed_v898_dec17/wordnet31.zip","2a9e7da7d0c17ad875e4171a4d28ae17ab6969c7d67f1cf0f59d65c66d0fdd37"],["research/artifacts/ed_v979_dec17/rows.npz","acc6ad560a96e3e0499133058e6e8e3096d5051b6607e20d6927cf92baefae45"],["research/artifacts/ed_v995_dec17/encoding.npz","25ba87cc5f7c700addde706575d9856c829d69c7d7d752f89c8628ea5c0397e7"],["research/artifacts/ed_v998_dec17/memory2489.npz","9acdf4010737f39e1ce2785a96c69d30c943dc444c3a3feecec4d71dcdbcbd45"],["research/artifacts/ed_v1005_dec17/domain.npz","f6a112d902f79cdf752d9c4a050cef0410e45b679dbf81cc27a9949fe13c691c"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Separate evidence paths: repeated lesson companions vs weak article-domain prediction excluding the candidate. No panel access.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])