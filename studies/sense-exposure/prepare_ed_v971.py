import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v971_dec17'
worker=P/'scripts/check_ed_v971.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v956_dec17/scoped.npz","ea9158582b4e5202432f7fa341adbfa3af43aff9fe068eefc1754427919e353b"],["research/artifacts/ed_v959_dec17/scoped.npz","019aae3546ee25afd16cd13be7e013555b2258aea209586f12a588d7039eb825"],["research/artifacts/ed_v967_dec17/switch.npz","251f95c193b22c013b6888db56e677b72f367dd4b0b222c859ea422bb8d788e7"],["research/artifacts/ed_v967_dec17/repeat.npz","606a3ef922e38864c3143299145fabf8eddcdb4f75ccb7a11d6c2a97db421f7a"],["research/artifacts/ed_v967_dec17/corpus.npz","c2c9555d7bee65b4a754daeb5663deba4c3da48c7a8b41dd87b8089490c16171"],["research/artifacts/ed_v954_dec17/labels.json","a4c0f68d5651139f831ed8b3f3cb8893ffa9710f2156df97918ff4c5d5695ea2"],["research/artifacts/ed_v954_dec17/sentences.json","740173c7b8b9dad0e50a5df34bdd2f491e4aa63181e088ced7e2d529caef662d"],["research/artifacts/ed_v958_dec17/sentences.json","b9a0977a2b2cb451a837446f98a040e51f7457951cfa11a9923992c794c49e46"],["research/artifacts/ed_v900_dec17/split.npz","407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23"],["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v942_dec17/translation.json","f21d86173cee4fb0fdd32579812e97b89d1a1a1e268bc494d9aa4d7f65549e67"],["research/artifacts/ed_v898_dec17/wordnet31.zip","2a9e7da7d0c17ad875e4171a4d28ae17ab6969c7d67f1cf0f59d65c66d0fdd37"],["research/artifacts/ed_v945_dec17/predictions.npz","f70113a0eb956e27e8f234a70bb20506ba935c4f06d4de92057045221662646a"],["research/artifacts/ed_v946c_dec17/choice.npz","f3e75a82dc0d184fc7b64aed8ca07b187a61d2545a0900e724168f50386e4fd5"],["research/artifacts/ed_v915b_dec17/contrasts.npz","cf720f4c8842a0b61bd1fb670214267f86398e376a0424109bbad38c77b0bb00"],["research/artifacts/ed_v966_dec17/model.npz","3aa3437c3eaf0bcc02161cc2576d9b9b4307248e48db66f2cc112e2b67f049e4"],["research/artifacts/ed_v970_dec17/switch.npz","d7806211a1a26e46cf34f1eb2669a2563d1474868c10d26daaeccc0204d2bba4"],["research/artifacts/ed_v970_dec17/repeat.npz","e98efc84210a03af18f159989364171be4173d4caa922eeb26d3fd07b7161ffd"],["research/artifacts/ed_v970_dec17/corpus.npz","cd774bfd721278a34ced6a7f6db9de73d1ba7dfe56c465802ddf4088cf13d78e"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Post-hoc verification of conditional and unconditional evidence on the same panels.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])