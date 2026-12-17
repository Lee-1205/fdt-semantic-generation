import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1059_dec17'
worker=P/'scripts/check_ed_v1059.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/grammar_ed_v966.py',P/'scripts/contexts_ed_v998.py',P/'scripts/field_ed_v1005.py',P/'scripts/carrier_ed_v1008.py',P/'scripts/scope_inputs_ed_v1034.py',P/'scripts/data_ed_v779.py']}
for path,d in [["research/artifacts/ed_v778_dec16/fb374d419588a4632f3f557e76b4b70aebbca790","446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"],["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v998_dec17/memory2489.npz","9acdf4010737f39e1ce2785a96c69d30c943dc444c3a3feecec4d71dcdbcbd45"],["research/artifacts/ed_v942_dec17/definition.npz","a2c928a0798a4d36856cb001efff21e0d1fc7c465ac9df3355a4800e1b914cc8"],["research/artifacts/ed_v1005_dec17/domain.npz","f6a112d902f79cdf752d9c4a050cef0410e45b679dbf81cc27a9949fe13c691c"],["research/artifacts/ed_v1008_dec17/basis.npz","9e48fdd626bd6ac823c640592a951a84d1fd9f0b3a3f2f6fdd7cc5cfa0354069"],["research/artifacts/ed_v1034_dec17/bpe.npy","8e9a7c401740955494913347546bc9a92e7b2f417b2440099e519526ba317e6d"],["research/artifacts/ed_v1058_dec17/fit_text.json","f94c586c6f53ab0bfbc2d5df471da5f351aaaab856291960dceced9e61b4bc13"],["research/artifacts/ed_v1058_dec17/positive_text.json","b5ef23229fec551eb5fda8e9af73c75bf3ef09040de8e3ab9ae7f407b3df94e1"],["research/artifacts/ed_v1058_dec17/upper_text.json","759a4934e8990d836896962a46429cb891d1318a7322dd3005d4c0ab616a3788"],["research/artifacts/ed_v1058_dec17/inner_text.json","7649ef65e3b54105e4f957f4b409b770334337bb64026c255b5300dd0a502c0d"],["research/artifacts/ed_v1058_dec17/reversed_text.json","96d533e07ba51c4dc669c58376e506013c040d1b9e15878b95494c3a3f8ffbf6"],["research/artifacts/ed_v1058_dec17/newverbs_text.json","3f762240042250f28f5432c973aad599c69a3481da470f3635da1f6a07d369eb"],["research/artifacts/ed_v1058_dec17/newsyntax_text.json","3d5b0183c125a2f6851d456de837865707791fadf4016f100a6f998a0ca3ea4c"],["research/artifacts/ed_v1058_dec17/adverbs_text.json","c549dd062cea23b3c272e087a9489aa2f1bbc7a9f052369a18cc7ae25e853b0d"],["research/artifacts/ed_v1058_dec17/plain_text.json","b86399289e32ea4371b762f2ee929d19e5862a4ce96ba39839088b2d413965dc"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Precompute raw-only V1034 features under immutable memory, BPE and C reserve.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])