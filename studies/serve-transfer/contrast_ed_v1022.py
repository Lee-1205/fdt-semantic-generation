"""Grammatical challenge from existing held inputs. Target-free textual variations only."""
def mutate(src,k):
    q=src.split()
    lo=q.index('that')+2
    hi=lo+(3 if q[lo]=='did'else 1)
    assert q[lo:hi] in [['served'],['did','not','serve']]
    return ' '.join(q[:lo]+k.split()+q[hi:])
def panels(lines):
    return {m:[mutate(s,t)for s in lines]for m,t in [
        ('did','did serve'),('didnot','did not serve'),('past','served'),('never','never served'),
        ('had','had served'),('hadnot','had not served'),('didactually','did actually serve'),('didnotever','did not ever serve'),
        ('hadalready','had already served'),('hadnever','had never served'),('actually','actually served'),('didreally','did really serve')]}
