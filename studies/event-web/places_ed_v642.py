"""Frozen weights, new name pairs, unmodified or unnegated controls."""
def make():
    out=[]
    for i in range(20):
        a,b=('Terv'+x+'lin' for x in ['aeiou'[i%5]+'ntsr'[i//5],'aeiou'[i%5]+'bklm'[i//5]])
        v=['touch','stop','call','help','invite'][i%5]
        mod=['deliberately','intentionally','knowingly','purposely'][i//5]
        for k,m in [('narrow',f'did not {mod} {v}'),('wide',f'{mod} did not {v}'),
                     ('neg',f'did not {v}'),('plain',f'did {mod} {v}'),
                     ('upper',f'did not say that I would {v}'),('lower',f'said that I would not {v}')]:
            out.append(dict(x=f'{a} {m} {b}.',person=a.lower(),other=b.lower(),verb=v,mod=mod,kind=k,id=i))
    return out
