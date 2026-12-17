"""Seal once, only after reviewed preflight. Training labels supervise train-only loss."""
from pathlib import Path
import sys,time,json,hashlib,shutil,ast
from ed_memory_v576 import Watch,LIMITS
P=Path(__file__).resolve().parents[1]
A=P/'research/artifacts/ed_v1024_dec17'
O=P/'runs/ed_v1024_dec17'
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def read(x):return json.loads(Path(x).read_bytes())
def write(x,d):
    with x.open('x')as f:json.dump(d,f,sort_keys=True,indent=1)
def plan():
    d=P/'research/artifacts/ed_v1023_dec17'
    r=read(d/'cpu_preflight_owned/final_status.json')
    assert r['status']=='CPU_PREFLIGHT_PASS'and r['exit']['all_owned_processes_gone']
    files={}
    for f in ['model_ed_v1024.py','owned_pre_ed_v788.py','prepare_ed_v1024.py','supervise_ed_v1024_gpu.py','run_ed_v1024_gpu.py','launch_ed_v1024.ps1','model_ed_v780.py','model_ed_v784.py','event_ed_v748.py','text_generation_support_v1.py','shard_ed_v747.py','ed_memory_v576.py','ed_memory_v512.py','supervise_querycount_partial9_20261027_v3.py','learning_io_v2.py','owned_output_size_v52.py']:
        file=P/'scripts'/f
        files[str(file)]=sha(file)
    data=P/'research/artifacts/ed_v1017_dec17'
    order=data/'order.npz'
    for file,digest in [["research/artifacts/ed_v1023_dec17/narrow.npy","6419af0091350f05502362d8c4ecbb910304f7f529100993da2a720333ef4232"],["research/artifacts/ed_v1023_dec17/broad.npy","84bcdd88f9f5174c8ff3d538547aaad666c53e4321715b941c14c7584cca8c5d"],["research/artifacts/ed_v1018_dec17/seen.npy","e21eccadb7ee2aa26851f75ab11f22a11d1f7307a662b7fdede9c31b0fd34f41"],["research/artifacts/ed_v1018_dec17/names.npy","e76b376d8495e7857df34fc2f30809cb1e4a61b78fda0d9661fa01c841c763a5"],["research/artifacts/ed_v1018_dec17/clues.npy","bf7b7ee0b65285ea9b38812f18a25db9b368b32974ba89a04b87e35dc3a1daa8"],["research/artifacts/ed_v1018_dec17/syntax.npy","7e60d78cdaad51cc39c537d2676bce8651ea1462aeba3e7000398755e4c20d7a"],["research/artifacts/ed_v1018_dec17/both.npy","a2cf7f13dd37132bb72e7c66da31b18d6de1b949a4caf4aaa45b4d8459218016"],["research/artifacts/ed_v1018_dec17/swap.npy","de9fa44252171d43e3c2f682e60422e8f01047a166f420deb9f0ce4ad5e6164c"],["research/artifacts/ed_v1018_dec17/neg.npy","3cd69ce1147bb07d0ac5b238e4fb0c95fd28c3fa9a7cc5a2016b4925f5ae9a92"],["research/artifacts/ed_v1018_dec17/count.npy","a2e9f4af4cbce05f6a66963f83f51167aeeff8dd688669a8dfdad6e1787ea112"],["research/artifacts/ed_v1018_dec17/day.npy","48dacaa91f19b9ec6db23dfa5bbdd0ba25218b0a67c8c6ced0eb2ef661a1c2b6"],["research/artifacts/ed_v1018_dec17/passive.npy","8216b5260072d5d8ebf9e2e31defe162ee2ecff2366e241dbf70339259cf7495"],["research/artifacts/ed_v1018_dec17/sense.npy","77874f7e2fe46402e6576887b97822c30b938a45d68d9eb1feeb0c007a32357d"],["research/artifacts/ed_v1017_dec17/train.npz","02fc4310937f8259be6134cfbed1d1652e9713f90f16bd2a0f85d3392e3f139a"],["research/artifacts/ed_v1017_dec17/order.npz","ed4c609c9f77ab68f8a109f7878c5f28658a683a2e87f1258b45e85eeca06cc8"],["research/artifacts/ed_v1017_dec17/table.npz","69d76730c6909a578e6acfdca114e49f1f0e9eeebf3cabec283e5e7e77bf301e"]]:
        assert sha(P/file)==digest
        files[str(P/file)]=digest
    return dict(read_only=False,order=str(order),features=str(data/'train.npz'),variants=['narrow','broad'],contract='reported_event',
        task='Fuzzy reported event to 20 English output slots. Paired 2 vs 16 clues. Verb form crossed with polarity. Full lexical readout and EOS. No decoder source input.',
        policy='Predeclared 11 groups of 512. Primary downstream frozen cross-form test V1022. Monitor regression on original panels. Secondary syntax and both, role and topic edits, memory ablation. No evaluation references.',
        loss='CE(roles mean)+CE(polarity)+CE(topic)+3x mean cosine loss up to and including EOS',optimizer='AdamW cosine .003 to .0006 wd .01 clip 1 fp32',
        root=str(P),output=str(O),schema='ed_v1024_raw',device='cuda',authorized=False,files=files,memory=LIMITS,seed=1019,train_rows=8192,gum=0,contrasts=0,epochs=12,total_exposure=196608,batch=128,
        max_attempts=1536,rows=5632,max_calls=1704,upper_calls=1704,token_cap=22,keep=[192,768],cpu_cache=16,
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
