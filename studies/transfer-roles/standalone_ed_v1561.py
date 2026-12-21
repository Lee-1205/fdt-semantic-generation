"""Single finite event extraction. Admits only covered constituents.
Support standalone active frames and the previous explicitly reported branch.
"""
import numpy as np
from transfer_roles_ed_v1554 import extract
from morph_ed_v1094 import propose
from link_ed_v1463 import Evidence

def expand(lines,graph,links,read,load,tick):
    msg,diag=extract(lines,graph,links,read,load,tick)
    a=Evidence(graph,read(1144,'classes'))
    g=read(1094,'grammar');tags=np.array(g['tags'])[a.g]
    end=set(read(1477,'temporal'));ix={w:i for i,w in enumerate(read(1096,'roots'))}
    words=[w.lower() for row in lines for w in row]
    vocab=load(1528,'vectors')['residual'];channel=load(1552,'channels')
    direction=channel['direction'];namebank=load(1553,'names')
    use=namebank['ok'];ids={w:k for k,w in enumerate(read(1553,'keys'))if use[k]}
    names=namebank['left']
    N=len(lines);detail=np.zeros((N,4,192),'f')
    # standalone, article needed, item modifier, origin determiner, destination determiner, date modifier
    scope=np.zeros((N,6),'?')
    audit=np.zeros((N,6),'?')
    people={'i','he','she','we','you','they','me','him','her','us','them'}
    prep={'to','from'}
    def isperson(j):
        return words[j]in people or a.pos['PROPN'][j]>.35 or tags[j]=='NNP'
    def det(j):
        return tags[j]in ('DT','PRP$','CD') or a.rel['det'][j]>.65
    def nm(j):return tags[j]in ('NN','NNS') or a.pos['NOUN'][j]>.50
    for i,line in enumerate(lines):
        if i%128==0:tick()
        if msg['valid'][i] or '<unk>' in line:continue
        lo=a.o[i];hi=a.o[i+1]
        if words[hi-1]=='.':hi-=1
        if hi-lo<3:continue
        subj=lo
        # A single observed main predicate and a sole subject in an independent clause.
        h=lo+1
        if not isperson(subj) or a.rel['nsubj'][lo]<.2:continue
        denial=words[h:h+2]==['did','not']
        if denial:h+=2
        if h>=hi-1 or a.rel['root'][h]<.30 or a.pos['VERB'][h]<.30:continue
        audit[i,0]=True
        lemma=propose(words[h],'VB'if denial else 'VBD',g)
        if lemma not in ix or 'v' not in g['known'].get(lemma,[]):continue
        if not denial and (words[h]==lemma or (tags[h]!='VBD' and words[h]+'|v' not in g['irregular'] and not words[h].endswith('ed'))):continue
        bias=direction[ix[lemma]]
        if abs(bias)<.2:continue
        audit[i,1]=True
        sign=bias>0
        date=-1;timeattr=-1
        if words[hi-1]in end:
            date=hi-1;hi-=1
        elif hi>=h+4 and words[hi-1]in ('morning','afternoon','evening','night','year','month','week') and words[hi-2]in ('last','this','yesterday'):
            date=hi-1;timeattr=hi-2;hi-=2
        left=h+1;right=hi
        party=-1;article=-1;order=0
        js=[j for j in range(left,hi) if words[j]in prep]
        if js:
            if len(js)!=1:continue
            right=js[0]
            if (words[right]=='from')!=sign:continue
            if right+2==hi and isperson(right+1):party=right+1
            elif right+3==hi and det(right+1)and nm(right+2):article=right+1;party=right+2
            else:continue
        elif left+1<hi and isperson(left) and (a.rel['iobj'][left]>.25 or (det(left+1)and not det(left))):
            if sign:continue
            party=left;left+=1;order=1
        if left>=right or right-left>3:continue
        audit[i,2]=True
        det0=left if left+1<right and det(left) else -1
        left+=int(det0>=0)
        obj=right-1
        if not(nm(obj)or words[obj]in ('it','them','this','that','something','everything','nothing','one')):continue
        if obj-left>1 or a.rel['obj'][obj]<.15:continue
        adj=-1
        if left!=obj:
            if max(a.rel['compound'][left],a.rel['amod'][left],a.rel['nummod'][left])<.25:continue
            adj=left
        audit[i,3]=True
        origin,dest=(party,subj) if sign else (subj,party)
        places=[-1,-1,-1,origin,dest,h,obj,det0,date]
        mods=[adj,article if sign else -1,article if not sign else -1,timeattr]
        slots=np.zeros_like(msg['roles'][i]);flags=np.zeros(9,'?');atts=np.zeros_like(detail[i])
        for j,z in enumerate(places+mods):
            if z<0:continue
            key=lemma if j==5 else propose(words[z],tags[z],g) if j==6 else words[z]
            if key in ix:
                if j<9:slots[j]=vocab[ix[key]]
                else:atts[j-9]=vocab[ix[key]]
            elif j in (3,4)and key in ids:
                slots[j]=names[ids[key]];flags[j]=True
            else:break
        else:
            audit[i,4]=True
            if not all(slots[j].any() for j,pos in enumerate(places)if pos>=0):continue
            msg['roles'][i]=slots;msg['names'][i]=flags
            msg['valid'][i]=True
            msg['style'][i]=[sign,order,denial,tags[obj]=='NNS']
            scope[i]=[True,det0>=0,*[j>=0 for j in mods]]
            detail[i]=atts;audit[i,5]=True
    return dict(msg,detail=detail,scope=scope),dict(diag,audit=audit)
