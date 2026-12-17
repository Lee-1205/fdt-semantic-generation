"""Experimental explicit location realization for human objects in present tense.
Only the binding controls the relative vs initial form. No access to word positions.
A delimiting comma is a punctuation convention. Readout abstains on missing facts."""
def express(core,phrase,role,plural,rules):
    if not core:return None
    if role==0:return core
    if not phrase or role not in (1,2):return None
    plan=rules['initial' if role==1 else 'order'].split()
    form=dict(relative=rules['relative'],cop=rules['plural' if plural else 'singular'],
              phrase=phrase,core=core)
    if role==1 and plan[0]=='phrase':form['phrase']+=' ,'
    return ' '.join(form[k]for k in plan)
def output(z,core,adj,rules):
    import numpy as np
    number=z['P'][z['offset'][:-1]+2,192:241].argmax(1)
    result={}
    for arm in ('plain','flip','mute'):
        result[arm]=[]
        for i,(sentence,word)in enumerate(zip(core,adj,strict=True)):
            h=word['role'] if word['strict']else 0
            r=h if arm=='plain' else 3-h if arm=='flip' and h else 0
            result[arm].append(express(sentence,word['text'],r,number[i]in (25,26),rules))
    assert result['mute']==core
    return result
