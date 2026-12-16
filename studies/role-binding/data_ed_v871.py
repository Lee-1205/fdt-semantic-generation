"""V871. Independent train/evaluation interventions. Never consume V870 targets."""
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
a=lambda v:Path('research/artifacts/ed_v%d_dec16'%v)
assert sha(a(870)/'inputs.json')=='db0f31304fb944a0e8ee57346b74c39082cf8be65ddab8c5b30bed7f429b842e'
assert sha(a(839)/'design.json')=='53c3905e4c0244d0ce9036d64f4e66ad3a8bda7434729379ce1a3094e789ed10'
locked=read(a(870)/'inputs.json')
seen.update(map(tuple,locked))
A,B,C=read(a(839)/'design.json')
# Bit 0 denotes action negation. Bit 1 denotes exclusion of the named candidate.
frames=[
 ('direct','Given the {a} and the {b}, {p} decided to hold the {c}.',0),
 ('future','After comparing the {a} and the {b}, {p} plans to hold the {c}.',0),
 ('ask','When offered the {a} and the {b}, did {p} hold the {c}?',0),
 ('night','Last night, between the {a} and the {b}, {p} chose to hold the {c}.',0),
 ('neg','Given the {a} and the {b}, {p} did not hold the {c}.',1),
 ('negfuture','After comparing the {a} and the {b}, {p} will not hold the {c}.',1),
 ('negtime','Between the {a} and the {b}, {p} never agreed to hold the {c}.',1),
 ('negchoose','Considering the {a} and the {b}, {p} chose not to hold the {c}.',1),
 ('except','Given the {a} and the {b}, {p} chose to hold one, but not the {c}.',2),
 ('avoid','After comparing the {a} and the {b}, {p} agreed to hold one but not the {c}.',2),
 ('exclude','Between the {a} and the {b}, {p} will hold the one other than the {c}.',2),
 ('other','Considering the {a} and the {b}, {p} will hold the other one instead of the {c}.',2)]
held=[
 ('positive','Faced with the {a} and the {b}, {p} wants to hold the {c}.',0),
 ('negative','Faced with the {a} and the {b}, {p} does not want to hold the {c}.',1),
 ('avoid','After a vote on the {a} and the {b}, {p} can hold one but not the {c}.',2),
 ('scope','Looking at the {a} and the {b}, {p} will hold one instead of the {c}.',2),
 ('quantity','After three calls about the {a} and the {b}, {p} will hold the {c} at 8 pm.',0),
 ('long','Before noon, after considering the {a} and the {b}, {p} will not hold the {c}.',1),
 ('across','The two options were the {a} and the {b}. After a pause, {p} chose to hold the {c}.',0),
 ('reorder','At noon {p} will hold the {c} of these two options, the {a} and the {b}.',0),
 ('distant','The two options listed in the letter were the {a} and the {b}. {body} Returning to the two options in the letter, {p} will hold the {c}.',0)]
roles=[('first','second'),('former','latter')]
train_names='Tom Lynn Ruth Kim Hugo Jay Ben Jane'.split()
new_names='Olivia Tyler Ella Liam Grace Dale Ian Kyle'.split()
assert not set(map(one,new_names))&set(map(one,train_names))
# Original background excludes all test nouns and all reference cues, same for opposite conditions.
blocks=[
 'The train arrived at the station just before dawn. A porter opened the doors and the passengers walked down to the river.',
 'A few children waited in the courtyard while the windows of the school were being cleaned. The rain was almost over.',
 'Inside the office a clerk checked the dates in a ledger and then placed it on a shelf beside the old clock.',
 'On the northern side of the park there was a small garden where visitors often stopped to rest on their way home.',
 'A bus came around the corner and the people at the stop formed a line. After a short delay they all got on board.',
 'The lights went out and a distant bell could be heard across the water. By then the clouds were beginning to break up.',
 'After the storm the old wooden bridge was still standing. Several neighbors met to inspect it and discussed repairs over lunch.',
 'On the road by the coast a group of travelers stopped near an empty house. The map they had brought showed a path leading down to the beach.',
 'A new sign beside the path reminded everyone to take their rubbish home. A man in a green coat was walking his dog there.']
def pairset(group,names,bank,limit,key):
    out=[]
    for fi,(label,frame,bits)in enumerate(bank):
        for i in range(limit):
            name=names[(i+fi)%len(names)]
            p=group[0][i]
            o=group[1][(i+5+fi)%12]
            # Both cue vocabularies appear in all training constructions.
            for ci,cues in enumerate(roles):
                if key=='C' and ci==1:continue
                prefix=' '.join(blocks[i%9:]+blocks[:i%9])+' ' if label=='long' else ''
                for orient in (0,1):
                    left,right=[(p,o),(o,p)][orient]
                    paired=[]
                    for side,cue in enumerate(cues):
                        text=prefix+frame.format(a=left,b=right,p=name,c=cue,body=' '.join((blocks[i%9:]+blocks[:i%9])*2) if label=='distant' else '')
                        x=e.encode_ordinary(text)
                        assert not tuple(x) in seen and e.decode(x)==text and len(x)<=512
                        seen.add(tuple(x))
                        assert all(x.count(one(k))==1 for k in (left,right,cue,'hold'))
                        ns=[x.index(one(left)),x.index(one(right))]
                        v=x.index(one('hold'));q=x.index(one(cue))
                        ind=side^(bits>>1)
                        dest=ns[ind];sense=orient^ind
                        y=x.copy();y[v]=one(['host','carry'][sense])
                        tag=dict(panel=key,family=label,group=[fi,i,ci],order=orient,ns=ns,verb=v,cue=q,side=side,excluded=bits>>1,negated=bits&1,referent=dest,sense=sense,expected=y)
                        paired.append((x,tag))
                    (x,k),(y,j)=paired
                    assert len(x)==len(y) and [b for b,(u,v)in enumerate(zip(x,y))if u!=v]==[k['cue']]==[j['cue']]
                    assert k['ns']==j['ns'] and k['verb']==j['verb'] and k['sense']!=j['sense'] and k['referent']!=j['referent']
                    out.extend(paired)
            check()
    return sorted(out,key=lambda x:hashlib.sha256(json.dumps(x[0]).encode()).digest())
train=pairset(A,train_names,frames,12,'A')
heldout=pairset(B,new_names,held,8,'B')+pairset(C,new_names,held[:4],6,'C')
assert not set(t for x,k in train for t in x)&set(one(s) for h in [B,C]for z in h for s in z)
assert not set(t for x,k in train for t in x)&set(map(one,new_names))
assert len(train)==1152 and len(heldout)==672
for split,data in [('train',train),('held',heldout),('locked',[(row,None) for row in locked])]:
    lens=sorted(len(x)for x,_ in data);lens0=lens.copy();calls=0
    while lens:
        j=1
        while j<len(lens) and (j+1)*lens[j]<=512:j+=1
        lens=lens[j:];calls+=1
    print(split,len(data),sum(lens0),max(lens0),calls)
if __name__=='__main__' and 'write' in __import__('sys').argv:
    check()
    dest=a(871)
    dest.mkdir()
    def save(k,y):
        f=dest/(k+'.json')
        with f.open('x')as fp: json.dump(y,fp,sort_keys=True)
        assert read(f)==y
        return sha(f)
    data={name:save(name,[x for x,_ in split]) for name,split in [('train',train),('held',heldout)]}
    data.update(supervision=save('supervision',[y for _,y in train]),scoring=save('scoring',[y for _,y in heldout]))
    print(save('manifest',dict(hashes=data,builder=sha(__file__),prior_input=sha(a(870)/'inputs.json'),seen_before=len(seen)-len(train)-len(heldout),
        source='authored',primary='joint both orientations and both cues, all positions counted, missed forms are errors',
        controls='position only, interaction only, ablate Kc, invert usage values. No fitting on B C or V870. No selected subset.',
        groups=dict(train=1152,B=576,C=96,locked=128),new_weights=0)))
