"""Counterfactuals for context vs determiner and word vs role. Training and score-only supervision."""
from data_ed_v828 import tokenizer,Watch,read,sha,Path,json,shutil
import re
w=Watch();w.check(True)
assert __debug__ and shutil.disk_usage('.').free>110*2**30
src=Path('research/artifacts/ed_v828_dec16')
assert sha(src/'gold.json')=='6c0520a7de3935743775db4627d83b45a438d37115ed29b8f91b128650599943'
old=read(src/'gold.json')
# Each condition crosses both readings with an indefinite or definite noun phrase.
panel="""hold|host|carry|meeting,bag;party,basket;concert,tray;conference,camera|festival,backpack;workshop,ladder;banquet,parcel;seminar,suitcase|gala,briefcase;parade,lantern;reunion,helmet;tournament,pillow
raise|lift|increase|flag,price;gate,fee;barrier,limit;curtain,salary|trophy,fare;lantern,penalty;platform,minimum wage;roof beam,allowance|drawbridge,tariff;bucket,quota;pole,fine;shade,deposit
save|rescue|store|swimmer,file;child,document;kitten,recording;drowning man,password|wounded pilot,spreadsheet;missing climber,backup;stranded tourist,screenshot;lost child,draft|diver,recipe;sailor,photograph;puppy,report;stranded camper,receipt
drop|lower|abandon|price,case;fee,plan;rate,project;cost,lawsuit|fare,claim;tax,campaign;asking price,strategy;speed limit,proposal|service fee,complaint;ticket price,request;room rate,demand;monthly payment,policy"""
# Negatives use the same BPE item in a different syntactic role, or an unrelated verb sense.
other="""run|A long run cleared my head.|They can run out of milk by Friday.
hold|The ship's hold was empty.|They will hold their breath.
see|The bishop left his see in May.|We should see a doctor.
get|That actor was a great get for the show.|I have to get to work.
draw|We agreed to a draw yesterday.|We will draw water from the well.
raise|The workers asked for a raise yesterday.|They will raise a family.
save|The keeper made a dramatic save at the end.|Will this save time?
call|It was a close call for the team.|We may call off the trip.
drop|A single drop fell from the leaf.|Please drop by tomorrow.
pick|She used a guitar pick on stage.|Don't pick a fight."""
enc=tokenizer().encode_ordinary
rows=[];x=[];seen={t[1] for t in old}
def add(g,text,verb,answer,meta):
    assert text not in seen
    seen.add(text)
    ids=enc(text);target=text.replace(' '+verb+' ',' '+answer+' ')
    loc=ids.index(enc(' '+verb)[0])
    tt=enc(target)
    assert len(tt)==len(ids) and ids[:loc]+ids[loc+1:]==tt[:loc]+tt[loc+1:] and len(enc(' '+verb))==1
    rows.append([g,text,verb,answer,loc,tt[loc],meta]);x.append(ids)
for line in panel.splitlines():
    v,l,r,*groups=line.split('|')
    for name,group in zip(('familiar','observed','fresh'),groups):
        for j,pair in enumerate(group.split(';')):
            for article in ['a','the']:
                for obj,ans in zip(pair.split(','),[l,r]):
                    add(name,'On Friday, Ellis may '+v+' '+article+' '+obj+'.',v,ans,[j,article,obj])
for line in other.splitlines():
    v,s,t=line.split('|')
    add('noun',s,v,v,[]);add('different',t,v,v,[])
assert len(rows)==212 and len(set(map(tuple,x)))==212
lens=list(map(len,x));order=sorted(range(len(x)),key=lens.__getitem__)
i=0;tiles=0
while i<len(order):
    j=i+1
    while j<len(order)and (j+1-i)*lens[order[j]]<=512:j+=1
    tiles+=1;i=j
print(sum(lens),max(lens),tiles)
out=Path('research/artifacts/ed_v833_dec16')
if __name__=='__main__' and 'write'in __import__('sys').argv:
    out.mkdir()
    for name,v in [('inputs',x),('score',rows)]:
        f=out/(name+'.json')
        with f.open('x')as fp:json.dump(v,fp)
        print(name,sha(f))
