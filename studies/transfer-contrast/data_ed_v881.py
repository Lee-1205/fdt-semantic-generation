"""V881. Prepare grouped TRAIN order and held panels. Offline only. See report for attribution."""
from pathlib import Path
import sys,json,time,re,hashlib,random,collections,shutil
from data_ed_v779 import tokenizer
from ed_memory_v576 import Watch
w=Watch()
w.check(True)
t0=time.monotonic()
def guard():
    w.check()
    assert __debug__ and time.monotonic()-t0<80 and shutil.disk_usage('.').free>110*2**30
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
root=Path('research/artifacts')
f=root/'ed_v817_dec16/gold.json'
assert sha(f)=='87a1901a80172bd2c55631a19efdabdf2fbd8722e8dd184daf9ba64722f58e51'
r=json.loads(f.read_bytes())
rows=r['rows'][:2872]
fit=[];val=[]
for x in rows[:2436]:
    (fit if int(hashlib.sha256(('881:'+x['doc']).encode()).hexdigest(),16)%6 else val).append(x)
web=rows[2436:]
assert [len(i)for i in [fit,val,web]]==[2006,430,436]
assert sum(len(set(x['doc']for x in a))for a in [fit,val,web])==len(set(x['doc']for x in rows))==535
classes=r['classes']
lem={l for x in fit for i,j,k,l,y in x['hits']}
assert len(classes)==40 and sum(y.startswith('n.') and l not in lem for x in val for i,j,k,l,y in x['hits'])==192
codec=tokenizer()
guard()
seen={tuple(x['ids'])for x in r['rows']}
# New English probes. Same surface and lead-in, different disambiguating evidence.
# Two distances per contrast, same target index within each quartet.
items="""fan|n.PERSON|n.ARTIFACT|The fan|requested a signed jersey from the goalkeeper|stopped spinning when the motor overheated
office|n.GROUP|n.LOCATION|Our office|rejected the proposed merger in a formal vote|lies four blocks north of the station
light|n.ARTIFACT|n.NATURALOBJECT|The light|was unplugged and packed in a box|came from the sun through a break in the clouds
date|n.EVENT|n.TIME|Their date|ended with a kiss on the doorstep|was written as a day, a month and a year
meal|n.EVENT|n.FOOD|The meal|lasted until midnight with a long interval for speeches|went cold in the refrigerator
order|n.COMMUNICATION|n.FOOD|My order|was transmitted electronically to the kitchen|was too salty to eat
store|n.GROUP|n.LOCATION|The store|promoted three workers to management|is just across the river from here
time|n.EVENT|n.TIME|I remember the time|we got lost in the fog|shown on the clock at sunset
took|v.motion|v.stative|The guide took|the hikers across the valley|two hours to check the maps
take|v.motion|v.stative|The crew will take|the cargo to the island|several days to fix the leak
see|v.perception|v.cognition|I see|the moon through the open hatch|why the original argument was flawed
feel|v.emotion|v.cognition|They feel|ashamed of their behavior|that the new proposal makes sense
had|v.consumption|v.stative|The twins had|soup and crackers for lunch|very different opinions about the result
get|v.change|v.possession|The players get|tired during a long season|a bonus for every victory
make|v.creation|v.stative|These machines make|paper cups from recycled cardboard|the warehouse very noisy
run|v.motion|v.social|The volunteers run|along the canal before breakfast|a shelter for abandoned pets"""
probes=[]
for j,s in enumerate(items.splitlines()):
    target,y0,y1,left,a,b=s.split('|')
    for gap in ['',', as the local reporter mentioned during a conversation with us on Tuesday,']:
        for suffix,y in [(a,y0),(b,y1)]:
            text=left+gap+' '+suffix+'.'
            ids=codec.encode_ordinary(text)
            prefix=codec.encode_ordinary(left)
            assert ids[:len(prefix)]==prefix and tuple(ids)not in seen and left.endswith(' '+target)
            assert y in classes
            seen.add(tuple(ids))
            pos=len(prefix)-1
            assert codec.decode_single_token_bytes(ids[pos]).strip().decode()==target
            probes.append(dict(doc='contrast'+str(j),hits=[[pos,pos,target,target,y]],ids=ids,text=text))
assert len(probes)==64
# GUM development. Score within its own native entity taxonomy only.
# Use complete sentences and single-token common noun mentions; ignore nested ambiguous annotations.
G=root/'ed_v170_gum_r218/en_gum-ud-dev.conllu'
assert sha(G)=='61d02ce27a143e9749118b1b9c314ac3da40f64ec17a6aaff5fc7b42704f7910'
gum=[];reason=collections.Counter()
for block in G.read_text(encoding='utf8').split('\n\n'):
    if '# sent_id = 'not in block:continue
    guard()
    sid=re.search(r'^# sent_id = (.+)$',block,re.M)[1]
    text=re.search(r'^# text = (.+)$',block,re.M)[1]
    ids=codec.encode_ordinary(text)
    if len(ids)>105 or tuple(ids)in seen:reason['long_or_overlap']+=1;continue
    parts=[codec.decode_single_token_bytes(i)for i in ids]
    assert b''.join(parts)==text.encode()
    start={};end={};cur=0
    for j,t in enumerate(parts):
        start[cur+len(t)-len(t.lstrip())]=j;cur+=len(t);end[cur]=j
    hits=[];cur=0;skip=set()
    for ln in block.splitlines():
        if not ln or ln.startswith('#'):continue
        z=ln.split('\t')
        if '.' in z[0]:continue
        if '-'in z[0]:
            a,b=map(int,z[0].split('-'));skip.update(range(a,b+1))
        elif int(z[0])in skip:continue
        while cur<len(text)and text[cur].isspace():cur+=1
        if not text.startswith(z[1],cur):break
        k=len(text[:cur].encode());cur+=len(z[1]);e=len(text[:cur].encode())
        a=re.search(r'(?:^|\|)Entity=([^|]+)',z[-1])
        if z[3]!='NOUN'or not z[1].isalpha() or not a or k not in start or e not in end:continue
        t=re.fullmatch(r'\(\d+-(\w+)-[^()]+\)',a[1])
        if not t:continue
        u,v=start[k],end[e]
        assert b''.join(parts[u:v+1]).lstrip()==z[1].encode()
        hits.append([u,v,z[1],z[2].lower(),t[1]])
    else:
        if text[cur:].strip():reason['incomplete']+=1;continue
        if hits:
            gum.append(dict(doc=sid.rsplit('-',1)[0],sid=sid,ids=ids,hits=hits))
            seen.add(tuple(ids))
        else:reason['no_eligible']+=1
        continue
    reason['alignment']+=1
guard()
# Pair across documents on a full identical subword sequence and POS with different labels.
# Each sentence appears exactly once in each epoch. Same packing in every arm.
groups=collections.defaultdict(list)
docs={};terms={};labels=[]
for i,x in enumerate(fit):
    for u,v,q,l,y in x['hits']:
        groups[(tuple(x['ids'][u:v+1]),y[0])].append((i,y))
        labels.append([i,v,classes.index(y),terms.setdefault(l,len(terms)),docs.setdefault(x['doc'],len(docs))])
assert len(labels)==7559
rng=random.Random(881)
order=[];packed=[]
for ep in range(6):
    guard()
    pairs=[];used=set()
    keys=list(groups);rng.shuffle(keys)
    for key in keys:
        G0=groups[key].copy();rng.shuffle(G0)
        for i,y in G0:
            if i in used:continue
            for j,t in G0:
                if j not in used and i!=j and t!=y and fit[i]['doc']!=fit[j]['doc']:
                    pairs.append([i,j]);used.update([i,j]);break
    singles=sorted(set(range(len(fit)))-used)
    rng.shuffle(singles)
    chunks=pairs+[singles[i:i+2]for i in range(0,len(singles),2)]
    rng.shuffle(chunks)
    chunks.sort(key=lambda p:max(len(fit[i]['ids'])for i in p)//10)
    straight=sum(chunks,[])
    assert len(straight)==2006 and sorted(straight)==list(range(2006))
    batches=[straight[j:j+48]for j in range(0,len(straight),48)]
    assert len(batches)==42 and len(batches[-1])==38
    rng.shuffle(batches)
    order.extend(batches);packed.append(len(pairs))
allrows=fit+val+web+probes+gum
inputs=[x['ids']for x in allrows]
select=[[i,v]for i,x in enumerate(allrows)if i>=2006 for u,v,*_ in x['hits']]
assert len({tuple(t) for t in inputs})==len(inputs) and max(map(len,inputs))<=105
assert len(set(map(tuple,select)))==len(select)
panels=[fit,val,web,probes,gum]
info=dict(nrows=list(map(len,panels)),hits=[sum(len(x['hits'])for x in a)for a in panels],
    tokens=sum(map(len,inputs)),docs=[len(set(x['doc']for x in a))for a in panels],train_tokens=sum(map(len,inputs[:2006])),
    novel=[sum(y.startswith('n')and l not in lem for x in a for u,v,q,l,y in x['hits'])for a in [val,web]],
    gum_skipped=dict(reason),gum_unseen=sum(l not in lem for x in gum for u,v,q,l,y in x['hits']),packed_pairs=packed)
print(info)
if sys.argv[1:]==['save']:
    out=root/'ed_v881_dec16';out.mkdir(exist_ok=False)
    for name,obj in dict(inputs=inputs,select=select,supervision=labels,order=order,meta=info,scoring=dict(classes=classes,rows=allrows)).items():
        dest=out/(name+'.json')
        with dest.open('x')as z:json.dump(obj,z)
        print(name,sha(dest))
guard()
