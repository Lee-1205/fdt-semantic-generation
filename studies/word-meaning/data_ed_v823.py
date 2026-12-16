from data_ed_v779 import tokenizer
from pathlib import Path
import json,hashlib,collections
raw="""feel|v.cognition|v.emotion|that the invoice is wrong|worried about the bill|that our plan is sound|relieved after the vote|that the offer is fair|angry about the delay|that the time is right|excited about the trip
see|v.perception|v.cognition|the boat on the lake|why the proposal failed|the tower in the distance|what the author intended|a tiny dot on the screen|how the trick works|the clouds over the fields|why the figures differ
had|v.stative|v.consumption|a spare key at home|a sandwich for lunch|a real talent for singing|tea with breakfast|a reason to leave|pasta for supper|a prior appointment|pancakes for breakfast
took|v.stative|v.motion|The inspection took three hours|A courier took the parcel downtown|The operation took an hour|The nurse took the child upstairs|The meeting took all morning|The pilot took the plane home|The test took five minutes|A neighbor took the cat to the clinic
time|n.EVENT|n.TIME|It was the first time we met|We had enough time to rest|This was the last time he called|The clock showed the wrong time|That was the only time I cried|There was little time to spare|This was the third time we tried|We spent some time in town
place|n.GROUP|n.LOCATION|The place employs ten cooks|We circled the place on a map|The place sells fresh bread|I marked the place where I fell|The place offers free shipping|The stone marks the place where we met|The place hired a manager|We found the place where the river bends
meal|n.FOOD|n.EVENT|I froze the meal in a container|They danced after the meal|I put the meal in the microwave|We argued during the meal|I tasted the meal before serving it|He called before the meal|They ate the meal with spoons|The meal lasted two hours
order|n.COMMUNICATION|n.FOOD|She wrote my order on a pad|I ate my order with a fork|He typed the order into the register|They fried my order in oil|They read the order aloud|I reheated my order in a pan|She recorded my order on the phone|We ate our order with chopsticks"""
filler=" In the meantime the afternoon passed quietly. A few people crossed the square and walked along the path beside the river. The library remained open until sunset and the lights came on across the street. A small bus arrived and a second one followed a little later. Clouds gathered over the city as the shops began to close. Nobody noticed the change in the weather."
def panel():
    tok=tokenizer()
    data=[];labels=[]
    for line in raw.splitlines():
        w,y,z,*phr=line.split('|')
        for i in range(4):
            a,b=phr[2*i:2*i+2]
            if w in ('feel','see','had'):a,b='I '+w+' '+a,'I '+w+' '+b
            for size in ('short','long'):
                dsp=filler if size=='long'else ''
                for turn,(x,t)in enumerate(((a,b),(b,a))):
                    sentence='Note: '+x+'.'+dsp+' '+t+'.'
                    ids=tok.encode_ordinary(sentence)
                    target=tok.encode_ordinary(' '+w)
                    assert len(target)==1
                    loc=[j for j,id in enumerate(ids)if id==target[0]]
                    assert len(loc)==2 and len(ids)<=128,(sentence,w,loc)
                    if turn:assert collections.Counter(data[-1])==collections.Counter(ids)
                    data.append(ids);labels.append([sentence,w,i,size,turn,loc,[y,z][::1-2*turn]])
    return data,labels
if __name__=='__main__':
    data,labels=panel()
    print(len(data),sum(map(len,data)),max(map(len,data)))
    out=Path('research/artifacts/ed_v823_dec16')
    out.mkdir(exist_ok=False)
    for name,obj in [('inputs',data),('labels',labels)]:
        f=out/(name+'.json')
        with f.open('x')as o:json.dump(obj,o)
        print(name,hashlib.sha256(f.read_bytes()).hexdigest())
