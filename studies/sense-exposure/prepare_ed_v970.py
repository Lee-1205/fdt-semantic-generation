import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v970_dec17'
worker=P/'scripts/check_ed_v970.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/residual_ed_v970.py']}
for path,d in [["research/artifacts/ed_v966_dec17/model.npz","3aa3437c3eaf0bcc02161cc2576d9b9b4307248e48db66f2cc112e2b67f049e4"],["research/artifacts/ed_v956_dec17/scoped.npz","ea9158582b4e5202432f7fa341adbfa3af43aff9fe068eefc1754427919e353b"],["research/artifacts/ed_v959_dec17/scoped.npz","019aae3546ee25afd16cd13be7e013555b2258aea209586f12a588d7039eb825"],["research/artifacts/ed_v945_dec17/predictions.npz","f70113a0eb956e27e8f234a70bb20506ba935c4f06d4de92057045221662646a"],["research/artifacts/ed_v900_dec17/split.npz","407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23"],["research/artifacts/ed_v913_dec17/unlabeled.npz","d1471317ce755b163f7bf516fea7bbc2df78e010fca6980e5b9926a89f3acc96"],["research/artifacts/ed_v969_dec17/prior.npz","0637b8507fa31679eeaa98388a4ad22ce17335c80fc8e6f6f6df58e9c53f329f"],["research/artifacts/ed_v967_dec17/switch.npz","251f95c193b22c013b6888db56e677b72f367dd4b0b222c859ea422bb8d788e7"],["research/artifacts/ed_v967_dec17/repeat.npz","606a3ef922e38864c3143299145fabf8eddcdb4f75ccb7a11d6c2a97db421f7a"],["research/artifacts/ed_v967_dec17/corpus.npz","c2c9555d7bee65b4a754daeb5663deba4c3da48c7a8b41dd87b8089490c16171"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Context-only, prior-only and mixed broad evidence after grammar. Check prior against saved V908 output. No evaluation information.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])