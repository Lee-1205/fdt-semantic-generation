import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1105_dec17'
worker=P/'scripts/check_ed_v1105.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/read_ed_v1102.py']}
for path,d in [["research/artifacts/ed_v1100_dec17/dev.npz","cc718620b67752490a837b782b1fd8e5b0e12b39c33d1d3a5e99f47fce1e64da"],["research/artifacts/ed_v1100_dec17/dev_audit.npz","9f868bc72382e4347f4a7a2193e745aa6ba1585ee4d1b17f6c560fd92d4cee6a"],["research/artifacts/ed_v1100_dec17/fit_audit.npz","89be668dcf5fba80c6dc0db480c9efa7639edde01646abd60c8ffdcdaaf18783"],["research/artifacts/ed_v1101_dec17/targets.npz","ab8d9d8af66c8447325839ba62cb17e420ce9a67c64922050822baeb9b97462e"],["research/artifacts/ed_v1102_dec17/probe.npz","c97a65b29730f5796d5d6bf28629be36810425174335e0fd10fa9727a4af3e7a"],["research/artifacts/ed_v1103_dec17/pred.npz","fb8a563e8501500efb0c306409ec4157345c9252d256e2328bd8fdfe9e29e8ee"],["research/artifacts/ed_v1104_dec17/score.npz","8d8af8894af11be20d69e80953227ddf2b54e8d732328174ae8600881a887449"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=2,solve_cap=0,updates=0,deadline_seconds=120,task="Frozen readout mechanism on 2800 donor contrasts. Compare question-specific score differences post hoc only. Never generate an answer from two candidates.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])