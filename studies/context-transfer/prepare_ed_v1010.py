"""Seal once, only after reviewed preflight. Training labels supervise train-only loss."""
from pathlib import Path
import sys,time,json,hashlib,shutil,ast
from ed_memory_v576 import Watch,LIMITS
P=Path(__file__).resolve().parents[1]
A=P/'research/artifacts/ed_v1010_dec17'
O=P/'runs/ed_v1010_dec17'
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def read(x):return json.loads(Path(x).read_bytes())
def write(x,d):
    with x.open('x')as f:json.dump(d,f,sort_keys=True,indent=1)
def plan():
    d=P/'research/artifacts/ed_v1009_dec17'
    r=read(d/'cpu_preflight_owned/final_status.json')
    assert r['status']=='CPU_PREFLIGHT_PASS'and r['exit']['all_owned_processes_gone']
    files={}
    for f in ['model_ed_v1010.py','owned_pre_ed_v788.py','prepare_ed_v1010.py','supervise_ed_v1010_gpu.py','run_ed_v1010_gpu.py','launch_ed_v1010.ps1','model_ed_v780.py','model_ed_v784.py','event_ed_v748.py','text_generation_support_v1.py','shard_ed_v747.py','ed_memory_v576.py','ed_memory_v512.py','supervise_querycount_partial9_20261027_v3.py','learning_io_v2.py','owned_output_size_v52.py']:
        file=P/'scripts'/f
        files[str(file)]=sha(file)
    order=d/'order.npz'
    for file,digest in [["research/artifacts/ed_v1009_dec17/train.npz","c1553c2943ec50dcf58203dfc88ce79de995953282456def1fdd50e8b841ae9a"],["research/artifacts/ed_v1009_dec17/order.npz","d6f48b95f56d7e2dcfee0d1e4ed0e53cd9d89d2dc5e4e4413470e718bfebf04a"],["research/artifacts/ed_v1009_dec17/basis.npz","9adcd35b4724f37fda47b88ef27ffa16e1710d45dec55ef1ac0efdd7eecb570a"],["research/artifacts/ed_v1008_dec17/fresh.npz","0826fbcde9a563e65e7858888951a17144e8c16c7aa6b3a369508351cdc37e61"],["research/artifacts/ed_v1008_dec17/test.npz","3d64d4a0a843dbe63ff2106542566877479d41649215bd31ec8e1d2b5ef1cda7"],["research/artifacts/ed_v1008_dec17/new.npz","e6878ee081317ffbc12d6500fe4368a2b62328f2ff2fd10daad972060bd0b789"]]:
        assert sha(P/file)==digest
        files[str(P/file)]=digest
    return dict(read_only=False,order=str(order),features=str(d/'train.npz'),variants=['graph','joint'],contract='group_parent',
        task='Decode one English parent word from induced numeric memberships only. Graph vs graph and usage. Same initialization and order.',
        policy='All classes, no source masks. Save after epochs 6 and 24. Final prediction on all 70184 carriers and 4 packs x 3 streams, no input labels. Exact off.',
        loss='cross_entropy over 5355',optimizer='AdamW cosine .003 to .0006 wd .01 clip 1 fp32',
        root=str(P),output=str(O),schema='ed_v1010_raw',device='cuda',authorized=False,files=files,memory=LIMITS,seed=1010,train_rows=36379,gum=0,contrasts=0,epochs=24,total_exposure=1746192,batch=512,
        max_attempts=3456,rows=70184,max_calls=3666,upper_calls=3666,token_cap=288,keep=[432,1728],cpu_cache=16,
        solve_cap=0,exact=False,usage=False,gold_condition=False,spell=False,preflight_max_calls=10,wall_seconds=900,max_output_bytes=480*2**20,disk_floor_GiB=102,start_GiB=110,minimum_vram=12*2**30)
def main():
    assert __debug__ and not O.exists()and shutil.disk_usage(P).free>=110*2**30
    w=Watch();w.check(True)
    q=A/'proposal.json';c=A/'checked.json'
    p=plan()
    if sys.argv[1:]==['prepare']:
        A.mkdir(exist_ok=False)

        write(q,p);print(sha(q));return
    assert read(q)==p
    f=A/'cpu_preflight_owned/final_status.json';s=read(f)
    assert s['status']=='CPU_PREFLIGHT_PASS'and s['exit']['all_owned_processes_gone'] and s['actual']['identity_verified'] and s['worker_exit_code']==0
    r=s['report'];assert r['plan_SHA']==sha(q)and r['read_only'] and r['frozen'] and r['full_shapes']and r['repeat']and not r['CUDA_initialized']
    assert r['temporary_steps']==6 and r['calls']['probe']==10
    review=dict(proposal=sha(q),status=sha(f))
    if sys.argv[1:]==['check']:write(c,review);print(review);return
    assert sys.argv[1:]==['seal'] and read(c)==review
    w.check(True);t=int(time.time());p.update(start=t,cutoff=t+780,deadline=t+900,authorized=True,checked=sha(c),**review)
    O.mkdir(exist_ok=False)

    write(O/'plan.json',p);print(sha(O/'plan.json'))
if __name__=='__main__':main()
