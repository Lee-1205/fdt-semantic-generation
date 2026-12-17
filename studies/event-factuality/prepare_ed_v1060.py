"""Seal once, only after reviewed preflight. Training labels supervise train-only loss."""
from pathlib import Path
import sys,time,json,hashlib,shutil,ast
from ed_memory_v576 import Watch,LIMITS
P=Path(__file__).resolve().parents[1]
A=P/'research/artifacts/ed_v1060_dec17'
O=P/'runs/ed_v1060_dec17'
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def read(x):return json.loads(Path(x).read_bytes())
def write(x,d):
    with x.open('x')as f:json.dump(d,f,sort_keys=True,indent=1)
def plan():
    d=P/'research/artifacts/ed_v1059_dec17'
    r=read(d/'cpu_preflight_owned/final_status.json')
    assert r['status']=='CPU_PREFLIGHT_PASS'and r['exit']['all_owned_processes_gone']
    files={}
    for f in ['model_ed_v1060.py','owned_pre_ed_v788.py','prepare_ed_v1060.py','supervise_ed_v1060_gpu.py','run_ed_v1060_gpu.py','launch_ed_v1060.ps1','model_ed_v780.py','model_ed_v784.py','event_ed_v748.py','text_generation_support_v1.py','shard_ed_v747.py','ed_memory_v576.py','ed_memory_v512.py','supervise_querycount_partial9_20261027_v3.py','learning_io_v2.py','owned_output_size_v52.py']:
        file=P/'scripts'/f
        files[str(file)]=sha(file)
    data=P/'research/artifacts/ed_v1058_dec17'
    order=data/'order.npz'
    for file,digest in [["research/artifacts/ed_v1058_dec17/order.npz","9c9ed459d774c1a3a6fabd180edd84d5121226f3b9204c55cbd82f4d1ea702b8"],["research/artifacts/ed_v1058_dec17/train.npz","245f61f1430d339e7656fe4894874c5bb884321b44048fcd6ed43a4ac40e2c61"],["research/artifacts/ed_v1034_dec17/bpe.npy","8e9a7c401740955494913347546bc9a92e7b2f417b2440099e519526ba317e6d"],["research/artifacts/ed_v1059_dec17/fit.npy","4eaa402142acad28a000df493d80012aab9bd25b30e7dfd1676edc424ddcd016"],["research/artifacts/ed_v1059_dec17/positive.npy","da1b223b255f30e0f722a84170a966d6bc11ffa9cbc32d38fd5dc1ed41fe0332"],["research/artifacts/ed_v1059_dec17/upper.npy","d464d571ef2774ef2f4a66da8f77944243feab4c68d418f8f6c7cb4b9d7299e9"],["research/artifacts/ed_v1059_dec17/inner.npy","a6d38bddb309d014f6fda57d4f3952daba1198458554d01308bb809f17200d6e"],["research/artifacts/ed_v1059_dec17/reversed.npy","b94ab2a90eb9995f497de90a465761c4cc25c8ab0e95406b773b05f38ee784e0"],["research/artifacts/ed_v1059_dec17/newverbs.npy","911212ef7d38f1e64cc4cedfc15fdb421a363b3bdf4d3d535ff2a2c15305543a"],["research/artifacts/ed_v1059_dec17/newsyntax.npy","f4e53e6839c2ba1dd210b8342e1ced3b66b54644cd8e10075a51bf1127d5451c"],["research/artifacts/ed_v1059_dec17/adverbs.npy","9a3bc6843c780cb38dc0998c6f45e5f8600c4a4f4166740ffacf7bdc803b262d"],["research/artifacts/ed_v1059_dec17/plain.npy","d1bb054a3114cc55425cf755f174d4087d95902084c93bc9dd6d7797c7bb1b97"]]:
        assert sha(P/file)==digest
        files[str(P/file)]=digest
    return dict(read_only=False,order=str(order),features=str(data/'train.npz'),variants=['lex','full'],contract='modal',
        task='Two nested English predicates. Fixed input features, compare removal of fuzzy memberships versus full inputs. Separate event status from matrix negation and embedded negation.',
        policy='8 panels x256. Unseen nouns and actors, withheld action verbs and syntax, negatives, controls. Four edits read only from predicted packets. No raw targets in inference.',
        loss='2*tag CE + action CE + modality CE + scope CE + 3 BPE cosine, EOS included',optimizer='AdamW cosine .003 to .0006 wd .01 clip 1 fp32',
        root=str(P),output=str(O),schema='ed_v1060_raw',device='cuda',authorized=False,files=files,memory=LIMITS,seed=1060,train_rows=8192,gum=0,contrasts=0,epochs=12,total_exposure=196608,batch=128,
        max_attempts=1536,rows=2048,max_calls=1584,upper_calls=1584,token_cap=40,keep=[192,768],cpu_cache=16,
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
