"""V835. One change to V830 training: cross articles for hold, matched counts."""
from data_ed_v828 import tokenizer,Watch,read,sha,Path,json,shutil
w=Watch();w.check(True)
src=Path('research/artifacts/ed_v828_dec16')
assert __debug__ and shutil.disk_usage('.').free>=110*2**30 and sha(src/'gold.json')=='6c0520a7de3935743775db4627d83b45a438d37115ed29b8f91b128650599943'
gold=read(src/'gold.json');enc=tokenizer().encode_ordinary
new=[];loc=[]
for i,(g,s,t,v,j,y,tag) in enumerate(gold[:640]):
    if v!='hold':continue
    if tag[0] in [3,7]:continue  # avoid exhibition and plural groceries
    if tag[1] in [1,3]:
        updated=s.replace('hold a ','hold the ')if 'hold a 'in s else s.replace('hold the ','hold a ')
        xx=enc(s);yy=enc(updated)
        assert len(xx)==len(yy)and [k for k,(a,b)in enumerate(zip(xx,yy))if a!=b]==[j[0]+1]
        loc.append(i);new.append(yy)
assert len(new)==24 and not {tuple(x)for x in new}&{tuple(enc(r[1]))for r in gold}
orig=read(src/'inputs.json')
swapped=orig.copy()
for i,x in zip(loc,new):swapped[i]=x
assert len(set(tuple(x)for x in swapped))==1040
print(len(new),sum(map(len,new)),max(map(len,new)))
print(loc)
dest=Path('research/artifacts/ed_v835_dec16')
if 'write'in __import__('sys').argv:
    dest.mkdir()
    for name,data in [('inputs',new),('replace',loc)]:
        f=dest/(name+'.json')
        with f.open('x')as fp:json.dump(data,fp)
        print(name,sha(f))
