import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1170_dec17'
worker=P/'scripts/check_ed_v1170.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists() and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v1114_dec17/vocab.json", "c67e364fe1a3cedf6255a27e5886db785d733710f71fc101f71963900ab39062"], ["research/artifacts/ed_v1096_dec17/roots.json", "ee33e8988582ea7399bf54e7073b9b492fe5837fd6191d61ad001abb79eb191d"], ["research/artifacts/ed_v1093_dec17/train_words.json", "746913f85df0b9a84d5d11f9f99d3cd85f9e895cad731dcb8f26f895d24338fb"], ["research/artifacts/ed_v1093_dec17/train_tags.json", "8e1a595613c7c7cdbd10c24c0136da74bc9789fdf97457e8447563471f72f76e"], ["research/artifacts/ed_v1157_dec17/source.json", "62cff7a0ca73a2764d18fbcea98dc10b39672be787b01ddb967056949941b668"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Lock second, untouched diagnostic with eighteen different names and objects, question, contrast, time, role, count and 36-event inputs. English only. No fit.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
