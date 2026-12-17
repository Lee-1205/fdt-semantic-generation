import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v999_dec17'
worker=P/'scripts/check_ed_v999.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/contexts_ed_v998.py',P/'scripts/grammar_ed_v966.py']}
for path,d in [["research/artifacts/ed_v973_dec17/scoped.npz","567ca198f255352fbb5f9c5f881fd10999cb2b4f30f342bcd3c9f2c9fde65750"],["research/artifacts/ed_v994_dec17/scoped.npz","2b86da064e5680ac261a19b9c3571ec0b32a7b99459eaaf2759d48ac29f0c468"],["research/artifacts/ed_v994_dec17/scores.npz","f0d71e12a774d45ec59ce4e95bc3da1c0c4054471a7bcdca639d82ba03b00ec2"],["research/artifacts/ed_v983_dec17/new.npz","dad10f0fcb89469413524ddb43963d099541b9346586a972c42fcf09ea2d620a"],["research/artifacts/ed_v945_dec17/predictions.npz","f70113a0eb956e27e8f234a70bb20506ba935c4f06d4de92057045221662646a"],["research/artifacts/ed_v900_dec17/split.npz","407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23"],["research/artifacts/ed_v983_dec17/corpus.npz","c0af66c86a510aad9984ad41ee45fa39a17413c81fe5dbecd6fc186afe9c2ff2"],["research/artifacts/ed_v998_dec17/memory0.npz","fcdb1d43344f49d669a1c140a183fa0741f1c971f3ba0d093cbbe455c3fd8682"],["research/artifacts/ed_v998_dec17/memory256.npz","20dbe19b0c865f5447fd7681bf66e9b73b491a5ec190e0f3e222e6df5ef8ede3"],["research/artifacts/ed_v998_dec17/memory2489.npz","9acdf4010737f39e1ce2785a96c69d30c943dc444c3a3feecec4d71dcdbcbd45"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Source-only all-site test. Frozen 3 checkpoints, teacher levels fixed by V993. Corpus has no authored lesson influences. V983 with_prior baseline. Primary new arm 2489_fit8, corpus 2489_fit0.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])