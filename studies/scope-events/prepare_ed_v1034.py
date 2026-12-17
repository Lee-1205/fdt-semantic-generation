import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1034_dec17'
worker=P/'scripts/check_ed_v1034.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/grammar_ed_v966.py',P/'scripts/contexts_ed_v998.py',P/'scripts/field_ed_v1005.py',P/'scripts/carrier_ed_v1008.py',P/'scripts/scope_inputs_ed_v1034.py',P/'scripts/data_ed_v779.py']}
for path,d in [["research/artifacts/ed_v778_dec16/fb374d419588a4632f3f557e76b4b70aebbca790","446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"],["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v998_dec17/memory2489.npz","9acdf4010737f39e1ce2785a96c69d30c943dc444c3a3feecec4d71dcdbcbd45"],["research/artifacts/ed_v942_dec17/definition.npz","a2c928a0798a4d36856cb001efff21e0d1fc7c465ac9df3355a4800e1b914cc8"],["research/artifacts/ed_v1005_dec17/domain.npz","f6a112d902f79cdf752d9c4a050cef0410e45b679dbf81cc27a9949fe13c691c"],["research/artifacts/ed_v1008_dec17/basis.npz","9e48fdd626bd6ac823c640592a951a84d1fd9f0b3a3f2f6fdd7cc5cfa0354069"],["research/artifacts/ed_v938_dec17/readout.pt","7f92dd7844fae8848c5c77696cf941ea206344dda72b9cfe5d5e41fd2b9917fc"],["research/artifacts/ed_v1033_dec17/fit_text.json","eddc747e2404026c25c7958e5d432d8a1578b8d20f74a08971db36d70a0f92d1"],["research/artifacts/ed_v1033_dec17/seen_text.json","e9dc63978e2c6bf73517a803427d239b356c01bdd7429ad963db8cc8e3b0e935"],["research/artifacts/ed_v1033_dec17/base_text.json","fb5a4b10f34df4ba654db053839cab0b54d65570a198e38077eb23a1c52611cc"],["research/artifacts/ed_v1033_dec17/reverse_text.json","ef7e8d7a937f5d808d4741b39dbd176b5a720eea6f3cd36af89224903f5096f9"],["research/artifacts/ed_v1033_dec17/scope_text.json","5af653cfaed6d8255d36737df775f89219c28b23cb6c090a28caf3e1e0cdf10d"],["research/artifacts/ed_v1033_dec17/number_text.json","e677d7a6971ebc177fe91a1a4956b5e0abef23d6d5baaac047d0a0a0db06cd37"],["research/artifacts/ed_v1033_dec17/day_text.json","b414aacdca1cb7964caf4e023bfa82c178a3779a4b3d1a90733cddc875569082"],["research/artifacts/ed_v1033_dec17/thing_text.json","a0f10cce13700143567f8acee24f46e8f120d6e1f6adb20504e7d77ff509eff4"],["research/artifacts/ed_v1033_dec17/predicate_text.json","d9434b0880c694ae534c3f2eb8a81b7da31d7d36a72e3420e63206eb1c6f9339"],["research/artifacts/ed_v1033_dec17/voice_text.json","90ba708272a7101ba4e4a1c2a04c46776206e276b5fb9ed0407f261557fdb202"],["research/artifacts/ed_v1033_dec17/syntax_text.json","0fb64133d5efdf85372a9909ab3b621877ca26f3a156ce522af468a018e3b244"],["research/artifacts/ed_v1033_dec17/combine_text.json","b90ede04cc2a7f4a04423267108cb6310c233777f3c7b7c3de4487297ea61460"],["research/artifacts/ed_v1033_dec17/shared_text.json","bd97590da813942d33b331b718d5b8314d869dc3e45908c122d0aa115e0a3f97"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Source-only o200k pooling on each orthographic token with fixed fuzzy word and usage distributions. No references.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])