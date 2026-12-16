"""Persistent memory audit. Local derivatives only. Zero model training, no context fed to static views."""
from pathlib import Path
import sys,time,os,csv,shutil,hashlib,re,json,math
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
from ed_memory_v576 import Watch
w=Watch();w.check(True);start=time.monotonic()
P=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(P),str(P/'src')]
import numpy as np
import torch
torch.set_num_threads(2)
from collections import Counter,defaultdict
from data_ed_v779 import tokenizer
from torch.nn import functional as F
tok=tokenizer()
A=P/'research/artifacts';D=P/'runs';G=A/'ed_v170_gum_r218'
O=P.parent/'outputs/FDT_ED_BPE_20261216_evidence'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def guard():
    w.check()
    if time.monotonic()-start>200 or shutil.disk_usage(P).free<105*2**30:raise RuntimeError('audit bound')
def run(v):return D/('ed_v%d_dec16'%v)
def save(p,data):
    with p.open('x')as f:json.dump(data,f,ensure_ascii=True,indent=1)
def load_arr(file):
    p=run(788)/file
    assert sha(p)==summary['outputs'][file]['sha']
    with np.load(p,allow_pickle=False)as z:return {k:z[k]for k in z.files}
assert sha(run(788)/'result.json')=='aec35f6d2296a764cb1c4c3d54d24cc58e3483b46a487e5e8bf1f9b0f5c08bae'
summary=read(run(788)/'result.json')
assert read(run(788)/'final_status.json')['exit']['all_owned_processes_gone']
base=read(run(752)/'plan.json')
path=A/'ed_v780_dec16/train.npy'
assert sha(path)=='7faaeda212550949963c895a7c118a5a2cc3c0e82e7c4a873260f98d85c34dc4'
train=np.load(path,mmap_mode='r')[:,:,0]
ids=train[train>=0]
freq=np.bincount(ids,minlength=199998)
seen=np.flatnonzero(freq)
labels={i:tok.decode([int(i)])for i in seen}
words=[int(i)for i in seen if re.fullmatch(' [A-Za-z]{3,}',labels[i])]
assert len(words)>12000
# External labels used only in the analysis. No access to TEST or any registered final split.
sfile=A/'ed_v710_dec16/scores.json';lineage=A/'ed_v710_dec16/lineage.json'
assert sha(sfile)=='60e163b82d507191013c13585bf3a7adb7e8d241daf58ea436cec967987f4c14'
assert sha(lineage)=='09064467d71a50d29e4008922635ed119850eed3914c288672e73da99bbaa30d'
def sources(split):
    if split=='train':
        for j,((sid,genre),rec) in enumerate(zip(read(lineage)['gum'],read(Path(base['natural'])),strict=True)):
            yield sid,j+12544,rec['x']
    else:
        for j,(rec,s) in enumerate(zip(read(sfile),read(Path(base['challenge'])))):
            if rec['use'] and rec['part']=='gum':yield rec['sid'],j,s
def tags(split):
    path=G/('en_gum-ud-'+split+'.conllu')
    assert sha(path)=={'train':'88c410ca6a51ccc79f9536d75feb1633421691165cd191f8137f8b37569a0329','dev':'61d02ce27a143e9749118b1b9c314ac3da40f64ec17a6aaff5fc7b42704f7910'}[split]
    meta={sid:(i,s)for sid,i,s in sources(split)}
    for block in path.read_text(encoding='utf8').strip().split('\n\n'):
        lines=block.splitlines()
        sid=next(l[12:]for l in lines if l.startswith('# sent_id = '))
        if sid not in meta:continue
        i,s=meta[sid]
        assert s==next(l[9:]for l in lines if l.startswith('# text = '))
        rows=[l.split('\t')for l in lines if l.split('\t')[0].isdigit()]
        # Keep uniquely attributed minimal heads. Skip coordinated multi-head annotations.
        mapping=defaultdict(set)
        for j,r in enumerate(rows):
            if 'Entity=' not in r[9]:continue
            part=r[9].split('Entity=')[1].split('|')[0]
            for typ,num in re.findall(r'\(\d+-([a-z]+)-[^-]+-[ns]+-[^-]+-(\d+)-',part):
                k=j+int(num)-1
                if j<=k<len(rows):mapping[k].add(typ)
        encoded=tok.encode_ordinary(s);parts=tok.decode_tokens_bytes(encoded)
        spans={};pos=0
        for k,b in enumerate(parts):
            spans[(pos+len(b)-len(b.lstrip()),pos+len(b))]=k;pos+=len(b)
        if split=='train':assert train[i,:len(encoded)].tolist()==encoded
        # Match a unique surface occurrence if UD multiword expansion would shift offsets.
        for k,types in mapping.items():
            r=rows[k];form=r[1];lemma=r[2].lower()
            if len(types)!=1 or r[3] not in ('NOUN','PROPN') or not re.fullmatch('[A-Za-z]{3,}',form):continue
            tokens=tok.encode_ordinary(' '+form)
            if len(tokens)!=1:continue
            matches=list(re.finditer(rb'(?<![A-Za-z])'+form.encode()+rb'(?![A-Za-z])',s.encode()))
            if len(matches)!=1:continue
            j=spans.get(matches[0].span())
            if j is None or encoded[j]!=tokens[0]:continue
            yield (lemma,tokens[0],r[3],next(iter(types)),i,j,split)
guard()
examples=list(tags('train'))+list(tags('dev'))
spec="bank|We withdrew cash from the bank yesterday.|The bank refused our mortgage application.|The ducks rested beside the bank of the river.|A willow grew on the muddy bank near the stream.\nbat|A small bat flew from the cave.|The bat slept upside down in the attic.|He swung the bat at the ball.|The player broke his wooden bat during practice.\ncrane|The crane caught a fish in the pond.|A white crane spread its wings.|The crane lifted the steel beam.|A worker operated the crane at the building site.\nseal|The seal dived beneath the ice.|The aquarium fed a young seal some fish.|The seal on the jar kept air out.|Check the rubber seal for leaks.\nspring|The flowers bloom in spring each year.|After winter the first days of spring felt warm.|A steel spring snapped inside the clock.|The mattress has a broken spring under the cover.\nmouse|The mouse escaped from the cat.|A gray mouse ate some cheese.|I clicked the mouse twice.|She plugged her mouse into the computer.\npitch|The violinist adjusted the pitch of one string.|The singer could hear the pitch of the note.|The players ran across the pitch before kickoff.|A referee inspected the muddy pitch after the match.\ndate|We marked the date on our calendar.|The letter bore no date at the top.|She removed the pit from a date before eating it.|A dried date tastes very sweet.\nbark|The dog gave a sharp bark outside.|One loud bark woke the neighbors.|Beetles hid under the bark of a tree.|We peeled a strip of bark from the trunk.\nrock|The climber stood on a rock above the valley.|A heavy rock blocked the trail.|The band plays rock at local clubs.|He prefers rock to jazz.\nclub|She joined a club for young writers.|The club elected its new president.|The guard carried a heavy wooden club.|He struck the door with a club in his hand.\nlight|The light from the sun faded.|I could barely read in the dim light.|Turn left at the traffic light near the school.|The driver stopped at a red light before the bridge.\nmatch|The football match ended in a draw.|Fans cheered after the final match of the season.|She struck a match to start the fire.|We lit the candle with a single match from the box.\ncoach|The coach trained the players after school.|Their coach chose the starting team.|A coach took visitors to the airport.|The passengers boarded the coach for London.\nfile|I saved the file on my laptop.|The folder contained a large image file from work.|The carpenter used a file to smooth the edge.|A metal file has sharp ridges for shaping steel.\nfan|A loyal fan asked for an autograph.|She has been a fan of that band for years.|The ceiling fan moved warm air around.|He switched on the fan to cool the room.\npalm|He held the coin in his palm for a minute.|A cut across her palm made writing painful.|A tall palm grew beside the beach.|Coconuts fell from a palm near the hotel.\nring|The bride wore a silver ring on her finger.|She sold a diamond ring to the jeweler.|The sudden ring of the telephone startled us.|I heard a faint ring from the doorbell.\nwatch|He checked his watch to see the time.|She wears a gold watch on her wrist.|The sailor took the night watch at sea.|The guards kept watch until dawn.\nport|The cargo ship arrived in port at dawn.|A fishing boat left the busy port before sunrise.|The cable fits into the port on your laptop.|Connect the keyboard to a spare port on the computer.\nbill|The waiter brought our bill after dessert.|We paid the electricity bill online.|The senate passed a bill on education.|Lawmakers debated the new bill for hours.\nyard|The children played in the yard behind our house.|We planted flowers in the front yard last summer.|A yard contains three feet.|The tailor measured a yard of cloth.\ncapital|The capital of France attracts many tourists.|The embassy moved to the capital of the country.|Investors provided capital for a new business.|The firm needs more capital to expand.\ncell|The prisoner spent years in a cell alone.|The guard locked the cell after dinner.|The scientist studied a cell under the microscope.|Each living cell contains genetic material.\nletter|She mailed a letter to her uncle.|The envelope held a long letter from home.|The first letter of the alphabet is A.|He spelled the word with one letter missing.\nboard|The carpenter cut a board with a saw.|He nailed a wooden board across the window.|The board appointed a new director.|Members of the board voted on the budget.\norgan|The heart is an organ that pumps blood.|A donor provided an organ for transplant.|The musician played the organ at church.|The old organ has hundreds of pipes.\nplant|I watered the plant on the windowsill.|The garden plant grew new leaves.|The steel plant employs a thousand workers.|A machine broke down at the manufacturing plant yesterday.\njam|We spread strawberry jam on toast.|She made a jar of jam from fresh berries.|The traffic jam delayed our bus.|Cars sat in a long jam on the highway.\nbass|The fisherman caught a bass in the lake.|A large bass swam under the boat.|She played bass in a jazz band.|The musician tuned his bass before the concert.\nkey|He unlocked the front door with a key from his pocket.|The spare key fits this rusty lock.|The orchestra played in the key of C.|We sang the song in a lower key this time.\ncourt|The judge entered the court before the trial.|The lawyer argued the case in court yesterday.|The tennis court was wet after the rain.|The players dribbled down the basketball court together."

folder=A/'ed_v798_dec16'
folder.mkdir(exist_ok=False)
stim=[];focus=[];keys=[]
for l in spec.splitlines():
    word,*contexts=l.split('|')
    assert len(contexts)==4
    for s in contexts:
        tokens=tok.encode_ordinary(s)
        span=list(re.finditer(r'\b'+word+r'\b',s));assert len(span)==1,(word,s)
        i=span[0].start();j=i+len(word)
        off=0;loc=[]
        for b,t in enumerate(tok.decode_tokens_bytes(tokens)):
            if max(off,i)<min(off+len(t),j):loc.append(b)
            off+=len(t)
        assert loc and tok.decode([tokens[k]for k in loc]).strip()==word
        focus.append((len(stim),loc));stim.append(tokens);keys.append(word)
assert len(stim)==128
from text_ed_v598 import split
seen=set()
for k in ('train','natural','parallel','challenge'):
    rows=read(Path(base[k]))
    seen.update(tuple(tok.encode_ordinary(s if isinstance(s,str) else s['x']))for s in rows)
assert not set(map(tuple,stim))&seen
save(folder/'gold.json',dict(spec=spec,labels=examples,focus=focus))
save(folder/'stim.json',stim)
# Only positions exported, never feed these to the network.
save(folder/'picks.json',[[0 if s=='train'else 1,i,j] for _,_,_,_,i,j,s in examples]+[[2,i,k]for i,loc in focus for k in loc])
print(len(examples),len(focus),max(map(len,stim)),sum(len(p) for _,p in focus),sha(folder/'picks.json'),sha(folder/'stim.json'))
guard()
