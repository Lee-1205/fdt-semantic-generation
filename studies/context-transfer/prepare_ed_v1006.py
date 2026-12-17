import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1006_dec17'
worker=P/'scripts/check_ed_v1006.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/grammar_ed_v966.py',P/'scripts/contexts_ed_v998.py',P/'scripts/field_ed_v1005.py']}
for path,d in [["research/artifacts/ed_v998_dec17/memory2489.npz","9acdf4010737f39e1ce2785a96c69d30c943dc444c3a3feecec4d71dcdbcbd45"],["research/artifacts/ed_v1005_dec17/domain.npz","f6a112d902f79cdf752d9c4a050cef0410e45b679dbf81cc27a9949fe13c691c"],["research/artifacts/ed_v994_dec17/scoped.npz","2b86da064e5680ac261a19b9c3571ec0b32a7b99459eaaf2759d48ac29f0c468"],["research/artifacts/ed_v994_dec17/scores.npz","f0d71e12a774d45ec59ce4e95bc3da1c0c4054471a7bcdca639d82ba03b00ec2"],["research/artifacts/ed_v1003_dec17/scoped.npz","b40136d8a556c98987e7613f43e71139dc9b4dc1061d57de37418ed009eafee3"],["research/artifacts/ed_v1003_dec17/scores.npz","f99c4faea170e3f8b7367200346c01fe78f0aa3c5c8003b452b774b97345e639"],["research/artifacts/ed_v973_dec17/scoped.npz","567ca198f255352fbb5f9c5f881fd10999cb2b4f30f342bcd3c9f2c9fde65750"],["research/artifacts/ed_v983_dec17/new.npz","dad10f0fcb89469413524ddb43963d099541b9346586a972c42fcf09ea2d620a"],["research/artifacts/ed_v999_dec17/test.npz","6efa3562f09ba1baab4167a96b1ae07412b0e86b17991d0d535b872711758d70"],["research/artifacts/ed_v999_dec17/new.npz","e8fa889903e1c0914c194aa500f24b6d1574731c694117d3eacd92d2d8bdae21"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="New 40 plus existing 32 and 576. Test all positions and all candidate senses without scoring files. Normal vs fit8 primary.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])