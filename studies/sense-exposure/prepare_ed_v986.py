import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v986_dec17'
worker=P/'scripts/check_ed_v986.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/usage_ed_v944.py',P/'scripts/association_ed_v982.py',P/'scripts/grammar_ed_v966.py']}
for path,d in [["research/artifacts/ed_v985_dec17/p10.npz","ed526af2df920656c418a3cdb8fb5db94e8a7c61384e9711256c7366b3a2138f"],["research/artifacts/ed_v985_dec17/p40.npz","6679170733d868b89ef904307e624887d21761f986704b4f394426e717b92a8f"],["research/artifacts/ed_v985_dec17/ctrl.npz","2742578826c90c0597edfbc56a4321eedc6a62cbdfbc6b0ebd8f77ba2351854f"],["research/artifacts/ed_v983_dec17/corpus.npz","c0af66c86a510aad9984ad41ee45fa39a17413c81fe5dbecd6fc186afe9c2ff2"],["research/artifacts/ed_v983_dec17/switch.npz","54840e933c398945e2588d09873f376ac6901d214b776998d03eab24a75e061c"],["research/artifacts/ed_v983_dec17/repeat.npz","606b1606ad993c6ec674574607c2fde915bb6ffe9b4dea7ecbea2b4d699aaacc"],["research/artifacts/ed_v983_dec17/new.npz","dad10f0fcb89469413524ddb43963d099541b9346586a972c42fcf09ea2d620a"],["research/artifacts/ed_v973_dec17/scoped.npz","567ca198f255352fbb5f9c5f881fd10999cb2b4f30f342bcd3c9f2c9fde65750"],["research/artifacts/ed_v973_dec17/scores.npz","6bf438af10c1699d7a65e16b9d65b3f59ec60c10ee8b3169bd513bea02c3da86"],["research/artifacts/ed_v956_dec17/scoped.npz","ea9158582b4e5202432f7fa341adbfa3af43aff9fe068eefc1754427919e353b"],["research/artifacts/ed_v959_dec17/scoped.npz","019aae3546ee25afd16cd13be7e013555b2258aea209586f12a588d7039eb825"],["research/artifacts/ed_v945_dec17/predictions.npz","f70113a0eb956e27e8f234a70bb20506ba935c4f06d4de92057045221662646a"],["research/artifacts/ed_v900_dec17/split.npz","407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23"],["research/artifacts/ed_v942_dec17/definition.npz","a2c928a0798a4d36856cb001efff21e0d1fc7c465ac9df3355a4800e1b914cc8"],["research/artifacts/ed_v967_dec17/corpus.npz","c2c9555d7bee65b4a754daeb5663deba4c3da48c7a8b41dd87b8089490c16171"],["research/artifacts/ed_v967_dec17/switch.npz","251f95c193b22c013b6888db56e677b72f367dd4b0b222c859ea422bb8d788e7"],["research/artifacts/ed_v967_dec17/repeat.npz","606a3ef922e38864c3143299145fabf8eddcdb4f75ccb7a11d6c2a97db421f7a"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Transfer the fixed 10%, 40%, shuffled-label models to all sites with V983 full reference.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])