"""Seal once, only after reviewed preflight. Training labels supervise train-only loss."""
from pathlib import Path
import sys,time,json,hashlib,shutil,ast
from ed_memory_v576 import Watch,LIMITS
P=Path(__file__).resolve().parents[1]
A=P/'research/artifacts/ed_v1343_dec17'
O=P/'runs/ed_v1343_dec17'
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def read(x):return json.loads(Path(x).read_bytes())
def write(x,d):
    with x.open('x')as f:json.dump(d,f,sort_keys=True,indent=1)
def plan():
    for n in (1144,1145):
        d=P/('research/artifacts/ed_v%d_dec17'%n)
        r=read(d/'cpu_preflight_owned/final_status.json')
        assert r['status']=='CPU_PREFLIGHT_PASS' and r['exit']['all_owned_processes_gone'] and r['actual']['identity_verified']
        assert r['report']['plan_SHA']==sha(d/'proposal.json')
    files={}
    for f in ['model_ed_v1146.py','model_ed_v1343.py','owned_pre_ed_v788.py','prepare_ed_v1343.py','supervise_ed_v1343_gpu.py','run_ed_v1343_gpu.py','launch_ed_v1343.ps1','text_generation_support_v1.py','shard_ed_v747.py','ed_memory_v576.py','ed_memory_v512.py','supervise_querycount_partial9_20261027_v3.py','learning_io_v2.py','owned_output_size_v52.py']:
        file=P/'scripts'/f
        files[str(file)]=sha(file)
    classes=P/'research/artifacts/ed_v1144_dec17/classes.json'
    assert sha(classes)=='7f047f2980fa9c4a5993c3c546d1564384b3bb36ebaebd971964caf651801af2'
    files[str(classes)]=sha(classes)
    assert files[str(P/'scripts/model_ed_v1146.py')]=='bbfd647c96a8e2c0bc1b5fe988704df3460550c39faa693b827886844a3e6e7c'
    data=P/'research/artifacts/ed_v1144_dec17'
    order=data/'order.npz'
    for file,digest in [["research/artifacts/ed_v1144_dec17/train.npz","aee382b4d9656a7b13618e4224066b5d4f39ef3be7effc6db994b64633ab4ead"],["research/artifacts/ed_v1144_dec17/order.npz","85fe5d7258ef1cd8b27e1d64829f0c3104f74b4b6397a1907813c64f6e7bc3e8"],["research/artifacts/ed_v1145_dec17/fit.npz","b8f4a01b53929d93f4587f1821b7c9fe3f4b87c38ce43d014a682e254895c572"],["research/artifacts/ed_v1145_dec17/dev.npz","debbfa02b7693c3d32f90ec054bfe9a418db44d57f32ab023cdc7ce443d21ffb"],["research/artifacts/ed_v1145_dec17/transfer.npz","31a1e7be1a72b5562327ae8b413e458dede0c825a0a0e306bd6234f169ab9666"],["research/artifacts/ed_v1145_dec17/swap.npz","09965c6ba9f1fb2c34faf773d242b2ca950fd26140c3970102d0882036091471"]]:
        assert sha(P/file)==digest
        files[str(P/file)]=digest
    return dict(read_only=False,order=str(order),features=str(data/'train.npz'),variants=['partial','null'],contract='partial_roles',
        task='Test whether single-argument verb supervision helps recover exact event triplets and whether explicitly representing absent arguments adds value. Compare the existing independent V1146 tree baseline without retraining it.',
        conditions=['normal','noC','noP','rotateC'],policy='Raw gate fixed log(3), distinct argument decoding. Compare exact triples, false positives and end-to-end readout. Null masses are diagnostic at primary readout. No tuning on DEV.',
        loss='Both V1146 tree loss plus mean CE over observed roles on single-argument verbs. Null arm also learns both role presences across all verbs using logsumexp vs fixed zero.',
        optimizer='AdamW .0016 warm70 cosine1932 to 12 percent, clip1 wd.01 fp32',
        root=str(P),output=str(O),schema='ed_v1343_raw',device='cuda',authorized=False,files=files,memory=LIMITS,seed=1146,train_rows=10281,gum=0,contrasts=0,epochs=12,total_exposure=246744,batch=64,
        max_attempts=3864,rows=3557,max_calls=4320,upper_calls=4320,token_cap=159,keep=[483,1932],cpu_cache=16,
        solve_cap=0,exact=False,usage=False,gold_condition=False,spell=False,preflight_max_calls=14,wall_seconds=900,max_output_bytes=192*2**20,disk_floor_GiB=102,start_GiB=108,minimum_vram=12*2**30)
def main():
    assert __debug__ and not O.exists()and shutil.disk_usage(P).free>=108*2**30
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
    assert r['temporary_steps']==6 and r['calls']['probe']==14
    review=dict(proposal=sha(q),status=sha(f))
    if sys.argv[1:]==['check']:write(c,review);print(review);return
    assert sys.argv[1:]==['seal'] and read(c)==review
    w.check(True);t=int(time.time());p.update(start=t,cutoff=t+780,deadline=t+900,authorized=True,checked=sha(c),**review)
    O.mkdir(exist_ok=False)

    write(O/'plan.json',p);print(sha(O/'plan.json'))
if __name__=='__main__':main()
