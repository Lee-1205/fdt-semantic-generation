import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v963_dec17'
worker=P/'scripts/check_ed_v963.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v956_dec17/scoped.npz","ea9158582b4e5202432f7fa341adbfa3af43aff9fe068eefc1754427919e353b"],["research/artifacts/ed_v959_dec17/scoped.npz","019aae3546ee25afd16cd13be7e013555b2258aea209586f12a588d7039eb825"],["research/artifacts/ed_v962_dec17/repeat.npz","8f95a1b22c317511084b2c4dfc0fae18fc20a79d96ce0f1a0e8c6980af476e56"],["research/artifacts/ed_v962_dec17/switch.npz","d4258e2c5be93fb876434865c9082ee33a47451a6646664e1c3f33944e784c02"],["research/artifacts/ed_v962_dec17/corpus.npz","3a5f87e883c0262e17fa626d58174ad17cda6666e2af99976e15b471f399b05d"],["research/artifacts/ed_v954_dec17/labels.json","a4c0f68d5651139f831ed8b3f3cb8893ffa9710f2156df97918ff4c5d5695ea2"],["research/artifacts/ed_v954_dec17/sentences.json","740173c7b8b9dad0e50a5df34bdd2f491e4aa63181e088ced7e2d529caef662d"],["research/artifacts/ed_v958_dec17/sentences.json","b9a0977a2b2cb451a837446f98a040e51f7457951cfa11a9923992c794c49e46"],["research/artifacts/ed_v900_dec17/split.npz","407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23"],["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v942_dec17/translation.json","f21d86173cee4fb0fdd32579812e97b89d1a1a1e268bc494d9aa4d7f65549e67"],["research/artifacts/ed_v898_dec17/wordnet31.zip","2a9e7da7d0c17ad875e4171a4d28ae17ab6969c7d67f1cf0f59d65c66d0fdd37"],["research/artifacts/ed_v945_dec17/predictions.npz","f70113a0eb956e27e8f234a70bb20506ba935c4f06d4de92057045221662646a"],["research/artifacts/ed_v946c_dec17/choice.npz","f3e75a82dc0d184fc7b64aed8ca07b187a61d2545a0900e724168f50386e4fd5"],["research/artifacts/ed_v915b_dec17/contrasts.npz","cf720f4c8842a0b61bd1fb670214267f86398e376a0424109bbad38c77b0bb00"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="No free parameters. Compare fixed training background subtraction on both repeated-noun panels and existing 66 English documents.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])