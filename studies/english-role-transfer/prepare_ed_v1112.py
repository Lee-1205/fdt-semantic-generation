import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1112_dec17'
worker=P/'scripts/check_ed_v1112.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v1104_dec17/score.npz","8d8af8894af11be20d69e80953227ddf2b54e8d732328174ae8600881a887449"],["research/artifacts/ed_v1103_dec17/pred.npz","fb8a563e8501500efb0c306409ec4157345c9252d256e2328bd8fdfe9e29e8ee"],["research/artifacts/ed_v1109_dec17/pred.npz","8c722c1750ec4e9b29cb620af5f2b7d7d0f53fbfec64b2462e0c449739cb93a5"],["research/artifacts/ed_v1111_dec17/pred.npz","5955702af8b8b76a794027f5a4b114de9e60970eeb72b6b2a3ee9bb61403318f"],["research/artifacts/ed_v1105_dec17/diagnostic.npz","454cbcef18d2869f6538594319abdd18592f83149526e9913b6e6b807cd1a3bd"],["research/artifacts/ed_v1107_dec17/dev.npz","2c5b705f4e709cbdea46bc2603d7716db4c5e873fffd1cd932e3d70ed4475431"],["research/artifacts/ed_v1108_dec17/weights.npz","489a25215912afc3cd79e3fc74f12b3515f07b07273494c8728e07d0cb72ecd9"],["research/artifacts/ed_v1110_dec17/weights.npz","e9b2288ada24e8aeb0312c8742ad22cb90384ef688a319dd554a4b561dd0340b"],["research/artifacts/ed_v1100_dec17/fit_audit.npz","89be668dcf5fba80c6dc0db480c9efa7639edde01646abd60c8ffdcdaaf18783"],["research/artifacts/ed_v1101_dec17/targets.npz","ab8d9d8af66c8447325839ba62cb17e420ce9a67c64922050822baeb9b97462e"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=18,solve_cap=0,updates=0,deadline_seconds=120,task="All ten arms rescored after prediction with 18 fixed-margin passes. Separate individual top-1 from correct response to both contexts.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])