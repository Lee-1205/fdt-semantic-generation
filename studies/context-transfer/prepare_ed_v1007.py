import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1007_dec17'
worker=P/'scripts/check_ed_v1007.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v998_dec17/audit.json","31e51694f1b71046b9481e2e168e4bc31982a7d6b04b18e3087f9b5f6e13534f"],["research/artifacts/ed_v993_dec17/test_labels.json","ba4f9df816191024a550965a25c3e7828a4414a0802a5ddd76373f0aedeed056"],["research/artifacts/ed_v1002_dec17/labels.json","494e887021c1f4df6a6c0bf0ac81958af8e197b4640a099621c9467eceb2d775"],["research/artifacts/ed_v994_dec17/scoped.npz","2b86da064e5680ac261a19b9c3571ec0b32a7b99459eaaf2759d48ac29f0c468"],["research/artifacts/ed_v1003_dec17/scoped.npz","b40136d8a556c98987e7613f43e71139dc9b4dc1061d57de37418ed009eafee3"],["research/artifacts/ed_v973_dec17/scoped.npz","567ca198f255352fbb5f9c5f881fd10999cb2b4f30f342bcd3c9f2c9fde65750"],["research/artifacts/ed_v974_dec17/details.json","ce7f01a71fe50f04ecd8bc2555a3443f40215e2fb91920333a4c6efb6fe42510"],["research/artifacts/ed_v1006_dec17/test.npz","fdda3510de4ddb94a208a3c79951cf054f77bd07d01d0af2c2e6f7d966c37ed9"],["research/artifacts/ed_v1006_dec17/fresh.npz","ef3050c541f03e81399029b592b26b5f10308f89cd16161863bbeb727d8fba47"],["research/artifacts/ed_v1006_dec17/new.npz","4142d4a8018aa085b6eeff665bbbf4dc82d17d91f7f3ccd33fecf7adb8fe1123"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Score separate, unprompted held and development outputs after V1006 closed. Report off-domain drift.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])