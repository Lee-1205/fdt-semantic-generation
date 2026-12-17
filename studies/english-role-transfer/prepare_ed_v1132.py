import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1132_dec17'
worker=P/'scripts/check_ed_v1132.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/mutate_ed_v1132.py']}
for path,d in [["research/artifacts/ed_v1093_dec17/dev_docs.json","e9772167399c1093287722e95efc3f0792139ae774f43e1972634f8fd1c4fb55"],["research/artifacts/ed_v1093_dec17/dev_words.json","45fc218d9677426ec2c93077a95b134cebf4c77f71e9c85c0c27ce2221c96dbd"],["research/artifacts/ed_v1093_dec17/train_words.json","746913f85df0b9a84d5d11f9f99d3cd85f9e895cad731dcb8f26f895d24338fb"],["research/artifacts/ed_v1121_dec17/docs.json","2603e6a8a82d6b8365551ff2d2582d5f0101a908929f3067ef514002914248e9"],["research/artifacts/ed_v1121_dec17/words.json","a2a0c28a0ff58ca75aeb6912ca2c45f5fb14dbd9debf06fede08d9418304d3d1"],["research/artifacts/ed_ewt_r217_dec15/en_ewt-ud-train.conllu","6fe5692f2e02198262483daba0626efe346dd19f0ce6c3ee7728b08af9b90a9c"],["research/artifacts/ed_ewt_r217_dec15/en_ewt-ud-dev.conllu","de507882611c54f19934f9a65d654b37f55a5c315da1794b9f13348b28b39c12"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Create all matched active nominal head swaps on both web panels with identical predicted-target grammatical class required only during test selection. No filtering by results.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])