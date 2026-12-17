"""D: resolve person from the subject's fuzzy coordinates. Form a long
spelling by default, or independently restore contracted orthography."""
import numpy as np
from operators_ed_v1220 import decode
from lexeme_ed_v1224 import project_weak,realize
def restore(z,y,short,tiny,table,rules,arm):
    assert arm in ('plain','personal','expanded','flat')
    P=z['P'][:,:192]
    R=P@table['root'].T
    S=P@table['pron'].T
    words=list(y['values'])
    inflect=rules['inflect'];negform=rules['negative']
    tags=np.asarray(rules['tags'])[z['P'][:,192:].argmax(1)]
    order=[]
    for ix,(l,r) in enumerate(zip(z['offset'],z['offset'][1:])):
        indices=list(y['order'][ix]);order.append(indices)
        contracted=set()
        for pos,i in enumerate(list(indices)):
            j=l+i
            if not z['clitic'][j] or not z['neg'][j] or z['kind'][j]!=15:continue
            if arm=='expanded':
                if words[j] in ("n't",'not'):words[j]='not'
                if z['modes'][ix,0] and indices.index(i)<indices.index(0):
                    indices.remove(i);indices.insert(indices.index(0)+1,i)
                continue
            if pos and z['kind'][l+indices[pos-1]] in (13,14) and words[j] in ("n't",'not'):
                contracted.add(l+indices[pos-1]);words[j]='nt' if tiny[j] else "n't"
        who=rules['pron'][S[l].argmax()]if S[l].max()>.99 and arm!='flat'else ''
        for j in range(l+3,r):
            if z['kind'][j]not in (13,14) or R[j].max()<=.99:continue
            key=rules['root'][R[j].argmax()]+'|'+tags[j]
            prefer=arm in ('plain','flat')and short[j]
            base=key+'|'+str(int(prefer))
            form=inflect.get(base+'|'+who,inflect.get(base))
            if arm in ('plain','flat','personal')and j in contracted and key in negform:
                form=negform[key]
            if form:words[j]=form[0]
        if arm=='expanded':
            for j in np.flatnonzero(z['clitic'][l:r])+l:
                if words[j]=="n't":words[j]='not'
    return realize(z,dict(y,values=words,order=order),[None]*len(words))
def read_all(z,style,load,read,guard,tick):
    short=style['short'];tiny=style['tiny']
    assert tiny.shape==short.shape and tiny.dtype==np.bool_
    assert short.shape==z['kind'].shape and short.dtype==np.bool_
    table=dict(load(1317,'table'));rule=read(1317,'reader')
    tick(2);b=dict(decode(z,load,read,guard));weak,info=project_weak(z,load,read,guard)
    y=realize(z,b['relation'],weak)
    result={'old_out':y}
    for arm in ('plain','expanded','personal','flat'):
        tick();result[arm]=restore(z,y,short,tiny,table,rule,arm)
    return result