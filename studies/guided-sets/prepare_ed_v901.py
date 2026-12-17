"""Seal once, only after reviewed preflight. Training labels supervise train-only loss."""
from pathlib import Path
import sys,time,json,hashlib,shutil,ast
from ed_memory_v576 import Watch,LIMITS
P=Path(__file__).resolve().parents[1]
A=P/'research/artifacts/ed_v901_dec17'
O=P/'runs/ed_v901_dec17'
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def read(x):return json.loads(Path(x).read_bytes())
def write(x,d):
    with x.open('x')as f:json.dump(d,f,sort_keys=True,indent=1)
def plan():
    d=P/'research/artifacts/ed_v900_dec17'
    r=read(d/'cpu_preflight_owned/final_status.json')
    assert r['status']=='CPU_PREFLIGHT_PASS'and r['exit']['all_owned_processes_gone']
    files={}
    for f in ['model_ed_v901.py','owned_pre_ed_v788.py','prepare_ed_v901.py','supervise_ed_v901_gpu.py','run_ed_v901_gpu.py','launch_ed_v901.ps1','model_ed_v780.py','model_ed_v784.py','event_ed_v748.py','compact_ed_v747.py','shard_ed_v747.py','ed_memory_v576.py','ed_memory_v512.py','supervise_querycount_partial9_20261027_v3.py','learning_io_v2.py','owned_output_size_v52.py']:
        file=P/'scripts'/f
        files[str(file)]=sha(file)
    files[str(d/'split.npz')]='407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23'
    files[str(d/'train_order.json')]='788fcd03b324cf85293676eb83c6a1982641f7c666bded65f5d1ebc91722a2e0'
    return dict(read_only=False,order=str(d/'train_order.json'),features=str(d/'split.npz'),variants=['seed','plain'],contract='fuzzy_sets',
        task='word membership across actual SemCor and V882 web outputs. Frozen upstream. 40 roots, 984 fine. No sentence retrieval.',
        policy='4 passes, EWT train repeated 4 per pass. Same start/order. Seed weights compiled without ranks. No evaluation annotations in model. Read all positions. Plain gets no seed. Seed off and withheld at test.',
        loss='CE contextual plus .2 CE prior on annotated train positions, all else ignored',
        analysis='Final only. EWT 1118 and 142 novel, 47 contrasts. Document-held SemCor. Independent GUM geometry. No winner selection.',
        optimizer='AdamW cosine .003 .095 .028 wd .01 except residual wd0 clip 1 fp32',control='V882-frozen-emissions',root=str(P),output=str(O),schema='ed_v901_raw',
        device='cuda',authorized=False,files=files,memory=LIMITS,seed=901,train_rows=30894,gum=405,contrasts=64,epochs=4,total_exposure=295296,batch=64,
        max_attempts=4616,rows=38838,max_calls=5300,upper_calls=5300,anchors=[1024,12],token_cap=6400,keep=[2308],cpu_cache=16,
        solve_cap=0,exact=False,usage=False,gold_condition=False,spell=False,preflight_max_calls=180,wall_seconds=900,max_output_bytes=360*2**20,disk_floor_GiB=102,start_GiB=110,minimum_vram=12*2**30)
def main():
    assert __debug__ and not O.exists()and shutil.disk_usage(P).free>=110*2**30
    w=Watch();w.check(True)
    q=A/'proposal.json';c=A/'checked.json'
    p=plan()
    if sys.argv[1:]==['prepare']:
        A.mkdir(exist_ok=False)
        for f in ('LICENSE','SemCor_README'):shutil.copyfile(P/'research/artifacts/ed_v900_dec17'/f,A/f)
        write(q,p);print(sha(q));return
    assert read(q)==p
    f=A/'cpu_preflight_owned/final_status.json';s=read(f)
    assert s['status']=='CPU_PREFLIGHT_PASS'and s['exit']['all_owned_processes_gone'] and s['actual']['identity_verified'] and s['worker_exit_code']==0
    r=s['report'];assert r['plan_SHA']==sha(q)and r['read_only'] and r['frozen'] and r['full_shapes']and r['repeat']and not r['CUDA_initialized']
    assert r['temporary_steps']==6 and r['calls']['probe']==14
    review=dict(proposal=sha(q),status=sha(f))
    if sys.argv[1:]==['check']:write(c,review);print(review);return
    assert sys.argv[1:]==['seal'] and read(c)==review
    w.check(True);t=int(time.time());p.update(start=t,cutoff=t+780,deadline=t+900,authorized=True,checked=sha(c),**review)
    O.mkdir(exist_ok=False)
    for f in ('LICENSE','SemCor_README'):shutil.copyfile(A/f,O/f)
    write(O/'plan.json',p);print(sha(O/'plan.json'))
if __name__=='__main__':main()
