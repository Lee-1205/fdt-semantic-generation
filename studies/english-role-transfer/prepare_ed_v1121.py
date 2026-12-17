import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1121_dec17'
worker=P/'scripts/check_ed_v1121.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/web_ed_v1113.py',P/'scripts/combine_ed_v1097.py',P/'scripts/components_ed_v1096.py',P/'scripts/morph_ed_v1094.py']}
for path,d in [["research/artifacts/ed_v1093_dec17/train_docs.json","3c8e0bde352eb877f3f0592269db42e963eccecc18ec5dafcd1e713892b82ea1"],["research/artifacts/ed_v1093_dec17/dev_docs.json","e9772167399c1093287722e95efc3f0792139ae774f43e1972634f8fd1c4fb55"],["research/artifacts/ed_v1093_dec17/train_words.json","746913f85df0b9a84d5d11f9f99d3cd85f9e895cad731dcb8f26f895d24338fb"],["research/artifacts/ed_v1093_dec17/dev_words.json","45fc218d9677426ec2c93077a95b134cebf4c77f71e9c85c0c27ce2221c96dbd"],["research/artifacts/ed_v1094_dec17/grammar.json","2c3989ac1111e6ac8f223ff88f1e32212e6c42c2128a51a7dddb91a9d397a4d7"],["research/artifacts/ed_v1096_dec17/model.npz","d1febf974b658b25b3092c1e06b3f62772a7adafb9e5139b4c7a38deefcd9e94"],["research/artifacts/ed_v1096_dec17/roots.json","ee33e8988582ea7399bf54e7073b9b492fe5837fd6191d61ad001abb79eb191d"],["research/artifacts/ed_ewt_r217_dec15/en_ewt-ud-train.conllu","6fe5692f2e02198262483daba0626efe346dd19f0ce6c3ee7728b08af9b90a9c"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=2,solve_cap=0,updates=0,deadline_seconds=120,task="English Web Treebank secondary transfer panel excluded from the current training and previous development documents. Two frozen passes. Read split and token fields only.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])