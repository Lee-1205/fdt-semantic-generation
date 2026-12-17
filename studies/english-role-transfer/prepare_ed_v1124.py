import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1124_dec17'
worker=P/'scripts/check_ed_v1124.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/gold_ed_v1114.py']}
for path,d in [["research/artifacts/ed_v1093_dec17/dev_words.json","45fc218d9677426ec2c93077a95b134cebf4c77f71e9c85c0c27ce2221c96dbd"],["research/artifacts/ed_v1093_dec17/dev_docs.json","e9772167399c1093287722e95efc3f0792139ae774f43e1972634f8fd1c4fb55"],["research/artifacts/ed_v1114_dec17/train.npz","4f8b0b2345ced54cee1673da63a59ce3879b02e28c82fc19a550fb510c2c3d78"],["research/artifacts/ed_v1114_dec17/dev.npz","3afca7addd89b407877f9ff2e1d7bcb5071bdcad03c7e6651c14586a5fb715a7"],["research/artifacts/ed_v1114_dec17/vocab.json","c67e364fe1a3cedf6255a27e5886db785d733710f71fc101f71963900ab39062"],["research/artifacts/ed_v1113_dec17/dev.npz","82072f0fea7c16e598fe803cddb34a0dc26df454e77ee2a7243e8cb3f6096b60"],["research/artifacts/ed_v1116_dec17/index.npz","7cb82874abb8f30d6a47c30848f8e4488c59feb4ab10a9dd4af3c7ad42984fa3"],["research/artifacts/ed_v1117_dec17/words.npz","30cc2a5200dd9181688b9ca5251f1cdbd1bd5d097a1c98039951d675ca21085a"],["research/artifacts/ed_v1120_dec17/conditional.npz","f8c3cf34b3424237dfe5171bd2d099f51a28d1fdd9511c21bd5d13d619f2e73a"],["research/artifacts/ed_v1120_dec17/spelled.json","abcf1a7c1c2de76f4c5b25f079d94c3c7f14c72a7eade77361e88cbfbbb8955a"],["research/artifacts/ed_v1121_dec17/docs.json","2603e6a8a82d6b8365551ff2d2582d5f0101a908929f3067ef514002914248e9"],["research/artifacts/ed_v1121_dec17/words.json","a2a0c28a0ff58ca75aeb6912ca2c45f5fb14dbd9debf06fede08d9418304d3d1"],["research/artifacts/ed_v1121_dec17/held.npz","3a539799f8a289f1b8b75f91c1b398f79a453e875c444a52f44d1b37e9663316"],["research/artifacts/ed_v1122_dec17/index.npz","4cd8e1b85b5402f06581251c4edce920410e039fa14e835b6d73c9fc20ffdd70"],["research/artifacts/ed_v1123_dec17/positions.npz","e838f39a7dcc5012d8e2627e8edce83db451621fa37802d374eb5f904c0d35be"],["research/artifacts/ed_v1123_dec17/signed.npz","baf818c6115a6452c40d48a1a14cc7a5a8116da98755881b64c73ef82b21b1de"],["research/artifacts/ed_v1123_dec17/dev_control.npz","37370a46befb8a96cda85a56374bc10969b7ca47ac562ee713783906d02c11fe"],["research/artifacts/ed_ewt_r217_dec15/en_ewt-ud-train.conllu","6fe5692f2e02198262483daba0626efe346dd19f0ce6c3ee7728b08af9b90a9c"],["research/artifacts/ed_ewt_r217_dec15/en_ewt-ud-dev.conllu","de507882611c54f19934f9a65d654b37f55a5c315da1794b9f13348b28b39c12"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Independent exact event evaluation on both existing English panels. Compare predicted sites and all-site readout, account for missing subjects, vocabulary, length and documents.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])