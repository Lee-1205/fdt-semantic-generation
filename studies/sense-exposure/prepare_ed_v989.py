import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v989_dec17'
worker=P/'scripts/check_ed_v989.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/reserve_ed_v989.py']}
for path,d in [["research/artifacts/ed_v982_dec17/all.npz","a7cb45417801f6ca28b4fbbc8bfb9c81b1edcb3b62ac5d07ae665ed1102f02ee"],["research/artifacts/ed_v983_dec17/corpus.npz","c0af66c86a510aad9984ad41ee45fa39a17413c81fe5dbecd6fc186afe9c2ff2"],["research/artifacts/ed_v983_dec17/switch.npz","54840e933c398945e2588d09873f376ac6901d214b776998d03eab24a75e061c"],["research/artifacts/ed_v983_dec17/repeat.npz","606b1606ad993c6ec674574607c2fde915bb6ffe9b4dea7ecbea2b4d699aaacc"],["research/artifacts/ed_v983_dec17/new.npz","dad10f0fcb89469413524ddb43963d099541b9346586a972c42fcf09ea2d620a"],["research/artifacts/ed_v973_dec17/scoped.npz","567ca198f255352fbb5f9c5f881fd10999cb2b4f30f342bcd3c9f2c9fde65750"],["research/artifacts/ed_v956_dec17/scoped.npz","ea9158582b4e5202432f7fa341adbfa3af43aff9fe068eefc1754427919e353b"],["research/artifacts/ed_v959_dec17/scoped.npz","019aae3546ee25afd16cd13be7e013555b2258aea209586f12a588d7039eb825"],["research/artifacts/ed_v945_dec17/predictions.npz","f70113a0eb956e27e8f234a70bb20506ba935c4f06d4de92057045221662646a"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Fix growing support bias by preserving previous probability of entirely unobserved meanings, plus a half-strength control. No target or site selection.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])