import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1104_dec17'
worker=P/'scripts/check_ed_v1104.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v946c_dec17/choice.npz","f3e75a82dc0d184fc7b64aed8ca07b187a61d2545a0900e724168f50386e4fd5"],["research/artifacts/ed_v900_dec17/scoring.json","9e9a3754e86756d3585446983f0a60358db9fa417ead363c87311c58f73b6361"],["research/artifacts/ed_v1101_dec17/vocab.json","247f463619ec72ae39bb193da9e6c73d1f620147d05a91736bb95b3bbc4e6acb"],["research/artifacts/ed_v1101_dec17/score_only.json","2b41d3bc6f3d8850ffa5c7e98aabe2f9b692619158b21d9615ff3ad43f57bb49"],["research/artifacts/ed_v1100_dec17/fit_audit.npz","89be668dcf5fba80c6dc0db480c9efa7639edde01646abd60c8ffdcdaaf18783"],["research/artifacts/ed_v1100_dec17/dev_audit.npz","9f868bc72382e4347f4a7a2193e745aa6ba1585ee4d1b17f6c560fd92d4cee6a"],["research/artifacts/ed_v1100_dec17/dev.npz","cc718620b67752490a837b782b1fd8e5b0e12b39c33d1d3a5e99f47fce1e64da"],["research/artifacts/ed_v1096_dec17/model.npz","d1febf974b658b25b3092c1e06b3f62772a7adafb9e5139b4c7a38deefcd9e94"],["research/artifacts/ed_v1101_dec17/targets.npz","ab8d9d8af66c8447325839ba62cb17e420ce9a67c64922050822baeb9b97462e"],["research/artifacts/ed_v1103_dec17/pred.npz","fb8a563e8501500efb0c306409ec4157345c9252d256e2328bd8fdfe9e29e8ee"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="After prediction only: absolute coverage, disjoint bases, same-address context swaps and clustered uncertainty; no neural calls.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])