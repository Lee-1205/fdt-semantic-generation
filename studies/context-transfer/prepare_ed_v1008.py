import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1008_dec17'
worker=P/'scripts/check_ed_v1008.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/carrier_ed_v1008.py']}
for path,d in [["research/artifacts/ed_v942_dec17/definition.npz","a2c928a0798a4d36856cb001efff21e0d1fc7c465ac9df3355a4800e1b914cc8"],["research/artifacts/ed_v998_dec17/memory2489.npz","9acdf4010737f39e1ce2785a96c69d30c943dc444c3a3feecec4d71dcdbcbd45"],["research/artifacts/ed_v994_dec17/scoped.npz","2b86da064e5680ac261a19b9c3571ec0b32a7b99459eaaf2759d48ac29f0c468"],["research/artifacts/ed_v1003_dec17/scoped.npz","b40136d8a556c98987e7613f43e71139dc9b4dc1061d57de37418ed009eafee3"],["research/artifacts/ed_v973_dec17/scoped.npz","567ca198f255352fbb5f9c5f881fd10999cb2b4f30f342bcd3c9f2c9fde65750"],["research/artifacts/ed_v1006_dec17/test.npz","fdda3510de4ddb94a208a3c79951cf054f77bd07d01d0af2c2e6f7d966c37ed9"],["research/artifacts/ed_v1006_dec17/fresh.npz","ef3050c541f03e81399029b592b26b5f10308f89cd16161863bbeb727d8fba47"],["research/artifacts/ed_v1006_dec17/new.npz","4142d4a8018aa085b6eeff665bbbf4dc82d17d91f7f3ccd33fecf7adb8fe1123"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Canonical group collision audit, then posterior-weighted 192+96 floating packet only. Usage centroids from train only.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])