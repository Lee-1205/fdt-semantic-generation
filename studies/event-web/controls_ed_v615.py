"""Authored structural contrasts, disjoint whole nouns. Offline construction only."""
def create():
    a='Quenlith Zevinda Armelune Torvessa Haldren Perynth Bricalla Wisneth Sornella Dalmira Vezaron Kestril'.split()
    b='Zarivon Quodessa Reynika Lavethan Curinelle Marovel Nimbren Thalvia Eldavin Fasrin Orvanna Zephrinel'.split()
    things='quorlets zibwicks glenpins rockspools latchvials brimtrays webchimes harpcoils waxrulers sunbrooches reedclips fernflasks'.split()
    docs=[]
    for i,(u,v,o) in enumerate(zip(a,b,things,strict=True)):
        s=f'{u} sent two {o} to {v} yesterday.'
        r=f'{v} sent two {o} to {u} yesterday.'
        z=f'{u} said that {v} bought two {o} yesterday.'
        d=dict(send=s,turn=r,report=z,denial=z.replace('said','did not say'),
               negative=z.replace('bought','did not buy'),count=z.replace('two','five'),
               when=z.replace('yesterday','today'),repeat=f'{u} said that {u} bought two {o} yesterday.',
               shift=f'On Monday, {v} received two {o} from {u} at the depot.',
               relative=f'The two {o} that {u} posted on Monday reached {v} today.',
               nested=f'After the meeting ended yesterday, {u} told the clerk that {v} had not received the two {o} from the depot, although the courier had signed the receipt on Monday.',
               double=s+' '+r)
        docs.extend(dict(block=i,sender=u,receiver=v,object=o,kind=k,x=x) for k,x in d.items())
    return docs
def exclusions():
    return ['The code is '+s+'.' for s in ('Quenlith','ZEVINDA','avrplqre','827764','Q55LM')]+[
        'The password was Zarivon.', 'The serial number is Torvessa.', 'Write the PIN Haldren.',
        'Try https://Zarivon.test/Quenlith.', 'Email Quenlith@Zarivon.test.', 'Use token Quenlith here.',
        'Reference ID: Nimbren.']
