import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1000_dec17'
worker=P/'scripts/check_ed_v1000.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v998_dec17/audit.json","31e51694f1b71046b9481e2e168e4bc31982a7d6b04b18e3087f9b5f6e13534f"],["research/artifacts/ed_v993_dec17/test_labels.json","ba4f9df816191024a550965a25c3e7828a4414a0802a5ddd76373f0aedeed056"],["research/artifacts/ed_v994_dec17/scoped.npz","2b86da064e5680ac261a19b9c3571ec0b32a7b99459eaaf2759d48ac29f0c468"],["research/artifacts/ed_v999_dec17/test.npz","6efa3562f09ba1baab4167a96b1ae07412b0e86b17991d0d535b872711758d70"],["research/artifacts/ed_v973_dec17/scoped.npz","567ca198f255352fbb5f9c5f881fd10999cb2b4f30f342bcd3c9f2c9fde65750"],["research/artifacts/ed_v974_dec17/details.json","ce7f01a71fe50f04ecd8bc2555a3443f40215e2fb91920333a4c6efb6fe42510"],["research/artifacts/ed_v999_dec17/new.npz","e8fa889903e1c0914c194aa500f24b6d1574731c694117d3eacd92d2d8bdae21"],["research/artifacts/ed_v966_dec17/model.npz","3aa3437c3eaf0bcc02161cc2576d9b9b4307248e48db66f2cc112e2b67f049e4"],["research/artifacts/ed_v900_dec17/split.npz","407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23"],["research/artifacts/ed_v945_dec17/predictions.npz","f70113a0eb956e27e8f234a70bb20506ba935c4f06d4de92057045221662646a"],["research/artifacts/ed_v946c_dec17/choice.npz","f3e75a82dc0d184fc7b64aed8ca07b187a61d2545a0900e724168f50386e4fd5"],["research/artifacts/ed_v915b_dec17/contrasts.npz","cf720f4c8842a0b61bd1fb670214267f86398e376a0424109bbad38c77b0bb00"],["research/artifacts/ed_v999_dec17/corpus.npz","980b8b7dbb09c2fe110830086d72e675e4e3fb5506953987ef1c8413b099899a"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Score every probe including ties and wrong senses. Paired grammar panels and independent natural corpus.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])