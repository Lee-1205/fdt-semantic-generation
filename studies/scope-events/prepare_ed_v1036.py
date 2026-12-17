"""Seal once, only after reviewed preflight. Training labels supervise train-only loss."""
from pathlib import Path
import sys,time,json,hashlib,shutil,ast
from ed_memory_v576 import Watch,LIMITS
P=Path(__file__).resolve().parents[1]
A=P/'research/artifacts/ed_v1036_dec17'
O=P/'runs/ed_v1036_dec17'
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def read(x):return json.loads(Path(x).read_bytes())
def write(x,d):
    with x.open('x')as f:json.dump(d,f,sort_keys=True,indent=1)
def plan():
    d=P/'research/artifacts/ed_v1034_dec17'
    r=read(d/'cpu_preflight_owned/final_status.json')
    assert r['status']=='CPU_PREFLIGHT_PASS'and r['exit']['all_owned_processes_gone']
    files={}
    for f in ['model_ed_v1036.py','owned_pre_ed_v788.py','prepare_ed_v1036.py','supervise_ed_v1036_gpu.py','run_ed_v1036_gpu.py','launch_ed_v1036.ps1','model_ed_v780.py','model_ed_v784.py','event_ed_v748.py','text_generation_support_v1.py','shard_ed_v747.py','ed_memory_v576.py','ed_memory_v512.py','supervise_querycount_partial9_20261027_v3.py','learning_io_v2.py','owned_output_size_v52.py']:
        file=P/'scripts'/f
        files[str(file)]=sha(file)
    data=P/'research/artifacts/ed_v1033_dec17'
    order=data/'order.npz'
    for file,digest in [["research/artifacts/ed_v1033_dec17/train.npz","e28a01b0d79e4ef2fca95cbe87d01f65c5f1d20f88c973b78587e108453fd761"],["research/artifacts/ed_v1033_dec17/order.npz","f46730b2efbdd3ee35885763128bfe8eb14079d8a5496799771a9135e0da4557"],["research/artifacts/ed_v1033_dec17/sign.npz","7583251a58eeebe9074915dfdb6a964fb9b9c23831e6b9d2c85c058cb521fb9d"],["research/artifacts/ed_v1034_dec17/bpe.npy","8e9a7c401740955494913347546bc9a92e7b2f417b2440099e519526ba317e6d"],["research/artifacts/ed_v1034_dec17/fit.npy","84cf40034e0c1b1fadc58e049ba9358ef26029a42a8469a581fcd0b2998b6a26"],["research/artifacts/ed_v1034_dec17/seen.npy","ffed8e66c94618c998afd97f3380e4af86e486c1d395c02bcce2350943e566d4"],["research/artifacts/ed_v1034_dec17/base.npy","bb571797152af8227e2a628e8b746e02c4de473fc2aa78b6f93a333d5de1a093"],["research/artifacts/ed_v1034_dec17/reverse.npy","11d31775eef1a0ac9d624faf35ef154cbd68916ae2cc72c401a8efbebd033f90"],["research/artifacts/ed_v1034_dec17/scope.npy","5d7dcf2ac6923cc2d78072ac2ef5fff10f91fec6d9f72cd06f38640c515b9b6e"],["research/artifacts/ed_v1034_dec17/number.npy","8e38024a75067e6ea47197acac81e115fa9cfebf30517c26dd12a5481f75d853"],["research/artifacts/ed_v1034_dec17/day.npy","8e6956063e0d025bc97ed7b550ad2c7bb3e0bf9a29b91cc911064220c0bdcf51"],["research/artifacts/ed_v1034_dec17/thing.npy","9c3b1019ae4094fefb73359865f2b626838079c7daf4ac9d099b6905756442f5"],["research/artifacts/ed_v1034_dec17/predicate.npy","60e0f173437aa4183b48938f3022ea4302aa73557849c48fe2b4c8d90a803e6c"],["research/artifacts/ed_v1034_dec17/voice.npy","2b6858874887b567bf13b2e0b9c6e35cac54a3d16f363b3258a989bd9d31f473"],["research/artifacts/ed_v1034_dec17/syntax.npy","43e15da2b9df2ae482b371b71ad1a17f96d0fcbae624a1639b9498cd36100e59"],["research/artifacts/ed_v1034_dec17/combine.npy","9f6814499c8ab40acbaffdd0aeeef5dbe440f600a08ec21380d7f3833314605c"],["research/artifacts/ed_v1034_dec17/shared.npy","3450cab297435aa4488b5138237d7c7bc0cc7b622b7d131dcb0a27f7e7e6dde9"]]:
        assert sha(P/file)==digest
        files[str(P/file)]=digest
    return dict(read_only=False,order=str(order),features=str(data/'train.npz'),variants=['middle','cut'],contract='scoped',
        task='Two scoped events. Compare deterministic midpoint to learned cut. Same tag supervision and data, output via V938 full 199998 BPE table plus EOS.',
        policy='12 panels 256 each. Primary base vs scope paired and reverse. Held syntax, actions, shared, new combinations. 3 ablations, including rotation of BPE channels. 6 packet interventions. No reference files in inference.',
        loss='2*tag CE + action CE + .25 sign CE + 3 BPE cosine, EOS included',optimizer='AdamW cosine .003 to .0006 wd .01 clip 1 fp32',
        root=str(P),output=str(O),schema='ed_v1036_raw',device='cuda',authorized=False,files=files,memory=LIMITS,seed=1036,train_rows=8192,gum=0,contrasts=0,epochs=12,total_exposure=196608,batch=128,
        max_attempts=1536,rows=3072,max_calls=1620,upper_calls=1620,token_cap=32,keep=[192,768],cpu_cache=16,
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
