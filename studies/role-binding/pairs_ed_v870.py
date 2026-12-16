"""V870. Preregister position-matched tests of word roles. Test only, no fitting."""
from pathlib import Path
from data_ed_v779 import tokenizer
from ed_memory_v576 import Watch
import hashlib,json,shutil,time,collections
w=Watch();w.check(True)
start=time.monotonic()
def check():
    w.check()
    assert __debug__ and time.monotonic()-start<30 and shutil.disk_usage('.').free>110*2**30
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(f):return json.loads(Path(f).read_bytes())
p=Path('runs/ed_v852_dec16/plan.json')
assert sha(p)=='c145abcf63d7ac7001bd77501ec0802940707c010ad72c0803c2768474e9f8af'
prior=read(p)
seen=set()
for k in ['input','new_input','readings']:
    assert sha(prior[k])==prior['files'][prior[k]]
    seen.update(map(tuple,read(prior[k])))
assert sha('scripts/data_ed_v779.py')=='ec4436f9b6034c73c8bdfd14a7915314a83c281b40677632470c9d4a8302fab9'
e=tokenizer()
def one(s):
    ids=e.encode_ordinary(' '+s)
    assert len(ids)==1
    return ids[0]
events='auction exhibition trial election premiere interview symposium carnival'.split()
objects='mug broom vase violin jacket necklace envelope toy'.split()
# Within-pair variants keep the same two noun positions and verb.
# The clause with "not" excludes one candidate. It does not negate the action.
templates=[
 ('former','Of the {a} and the {b}, Dana will hold the {cue}.',['former','latter'],False),
 ('ordinal','Of the {a} and the {b}, Rowan will hold only the {cue}.',['first','second'],False),
 ('exclude','Of the {a} and the {b}, Dana will hold one but not the {cue}.',['first','second'],True),
 ('time','At noon, after discussing the {a} and the {b}, Rowan will hold the {cue}.',['first','second'],False)]
# Independent randomized order. Input file has no pair names, offsets or classes.
rows=[]
for t,fmt,choices,invert in templates:
    for i,(noun,obj)in enumerate(zip(events,objects)):
        for order in range(2):
            a,b=(obj,noun)if order else (noun,obj)
            ids0=[]
            for idx,cue in enumerate(choices):
                text=fmt.format(a=a,b=b,cue=cue)
                ids=e.encode_ordinary(text)
                assert tuple(ids) not in seen and e.decode(ids)==text
                seen.add(tuple(ids))
                for k in [one(a),one(b),one('hold'),one(cue)]:assert ids.count(k)==1
                ns=[ids.index(one(a)),ids.index(one(b))]
                q=ids.index(one('hold'))
                target=idx^int(invert)
                answer=order^target
                goal=ids.copy()
                goal[q]=one(['host','carry'][answer])
                key=dict(family=t,pair=[i,order],ns=ns,verb=q,cue=ids.index(one(cue)),referent=ns[target],sense=answer,expected=goal)
                ids0.append((ids,key))
                rows.append((ids,key))
            (x,l),(y,r)=ids0
            assert len(x)==len(y) and l['ns']==r['ns'] and l['verb']==r['verb']
            assert [j for j,(u,v)in enumerate(zip(x,y))if u!=v]==[l['cue']]==[r['cue']]
            assert l['referent']!=r['referent'] and l['sense']!=r['sense']
        check()
assert len(rows)==128
rows.sort(key=lambda z:hashlib.sha256(('870'+json.dumps(z[0])).encode()).digest())
bucket=collections.defaultdict(list)
for x,l in rows:bucket[(len(x),*l['ns'],l['verb'])].append(l['sense'])
assert all(2*sum(g)==len(g) for g in bucket.values())
check()
O=Path('research/artifacts/ed_v870_dec16')
O.mkdir()
def emit(k,t):
    target=O/(k+'.json')
    with target.open('x')as fp:json.dump(t,fp,sort_keys=True)
    assert read(target)==t
    return sha(target)
ip=emit('inputs',[x for x,y in rows])
sp=emit('scoring',[y for x,y in rows])
m=dict(status='TEST_ONLY_PREREGISTERED',model_calls=0,rows=128,pairs=64,terms=16,positions=sum(len(x)for x,y in rows),
    same_length_fixed_positions=True,one_cue_changes=True,unseen_in=['V839','V842','V850'],unseen_words=False,
    input_sha=ip,scoring_sha=sp,script_sha=sha(__file__),source_plan_sha=sha(p),
    metrics=['joint role and word for both members of pair','both noun orders','whole output','stray edits','report separately by family'],
    position_only_upper_bound={'correct':64,'pair_correct':0},
    scope='Frozen V784/V852. Same authorized episode, no state shared between prompts. Test verb binding only. Never train on these rows. No gold position, cue map, class or exact. Contrast written evidence swap, position, interaction, context erased. Compare fixed control and separate new split in future.')
print(m,emit('manifest',m))
