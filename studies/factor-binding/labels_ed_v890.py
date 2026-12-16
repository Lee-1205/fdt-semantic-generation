from pathlib import Path
import sys,hashlib,json,shutil,time,random
from ed_memory_v576 import Watch
from data_ed_v779 import tokenizer
w=Watch();w.check(True);t0=time.monotonic()
def check():
    w.check();assert __debug__ and time.monotonic()-t0<45 and shutil.disk_usage('.').free>110*2**30
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
root=Path('research/artifacts')
x=root/'ed_v888_dec16'
y=root/'ed_v881_dec16'
assert sha(x/'inputs.json')=='0a3aa406c78882b44b62f20f594cf892b53f7abaf4e11440ac1228df8f78820d'
assert sha(x/'loss.json')=='a37e4bc5c83520f4a27b8f9928d485981000c31679b368a9e881dccc7bf5f9f4'
assert sha(y/'order.json')=='24a346cfd7d4638fae63eec78391469547425d731099f575ba5a39ddb6b5ed2f'
tt=tokenizer()
X=read(x/'inputs.json')[:864]
L=read(x/'loss.json')
new=[]
for row,(site,label,a,b,r)in zip(X,L,strict=True):
    assert row.count(4207)==1
    if label>=0:assert row[site]==4207
    else:assert site==-1
    if label<0:
        assert a==b==r==-1
        new.append([site,label,a,b,r,-1,-1,-1,-1])
    else:
        attr={'color':0,'shade':0,'mass':1,'weight':1}
        decode=lambda i:tt.decode([row[i]]).strip()
        aa,bb=attr[decode(a)],attr[decode(b)]
        ref=['former','latter'].index(decode(r))
        assert aa!=bb and label==[aa,bb][ref]
        out=tt.encode_ordinary(' '+['pale','lightweight'][label])
        assert len(out)==1 and out[0]not in row
        new.append([site,label,a,b,r,aa,bb,ref,out[0]])
rng=random.Random(890)
web=read(y/'order.json')
order=[]
for e in range(6):
    check()
    ids=list(range(864));rng.shuffle(ids)
    for j in range(42):order.append([web[42*e+j],ids[j*864//42:(j+1)*864//42]])
    rows=order[-42:]
    assert sorted(sum([s[0] for s in rows],[]))==list(range(2006))
    assert sorted(sum([s[1] for s in rows],[]))==list(range(864))
    assert all(sum(k<768 for k in u)>3 for g,u in rows)
print(len(new),len(order))
if sys.argv[1:]==['save']:
    a=root/'ed_v890_data_dec16'
    a.mkdir(exist_ok=False)
    for name,v in [('order',order),('labels',new)]:
        f=a/(name+'.json')
        with f.open('x')as fp:json.dump(v,fp)
        print(name,sha(f))
check()
