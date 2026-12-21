"""Index-only grammar contract. No model calls, files, labels or trained parameters."""
from frame_ed_v1602 import analyze

def run():
    n=0
    for pas in (0,1):
        for neg in (0,1):
            for qty in (0,1):
                for ending in (0,1):
                    for mod in (0,1):
                        for det in (0,1):
                            agent=[('NNP','obl:agent' if pas else 'nsubj','')]
                            noun=[('DT','det','article')]*det+[('CD','nummod','')]*qty+[('JJ','amod','')]*mod
                            noun.append(('NNS' if qty else 'NN','nsubj:pass' if pas else 'obj',''))
                            aux=[('VBD','aux:pass','were' if qty else 'was')] if pas else [('VBD','aux','do')]*neg
                            pred=aux+[('RB','advmod','not')]*neg+[('VBN' if pas else 'VB' if neg else 'VBD','root','')]
                            tokens=(noun+pred+[('IN','case','by')]+agent if pas else agent+pred+noun)
                            tokens+=[('NN','obl','time')]*ending
                            frame=analyze(*zip(*tokens))
                            assert frame and frame.passive==pas and frame.negative==neg and frame.plural==qty
                            assert all((getattr(frame,k)>=0)==flag for k,flag in zip(('determiner','number','modifier','time'),(det,qty,mod,ending)))
                            assert [tokens[i] for i in frame.content()]==agent+pred[-1:]+noun+[('NN','obl','time')]*ending
                            for extra in [('MD','aux',''),('CC','cc',''),('RB','advmod','not'),('VB','ccomp','')]:
                                assert analyze(*zip(*(tokens+[extra]))) is None
                            if neg:
                                t=tokens.copy()
                                t[frame.predicate-1]=('RB','advmod','')
                                assert analyze(*zip(*t)) is None
                            n+=1
    assert analyze([],[],[]) is None
    print('verified abstract combinations',n)
if __name__=='__main__':
    assert __debug__
    run()
