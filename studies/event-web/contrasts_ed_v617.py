"""Design before measurement, no answers in worker."""
def contrast():
    names='Beraned Wintrova Sodelith Belvran Elvalin Doriva Kevolan Jesrith'.split()
    other='Venorin Galvensa Torilan Folmira Selvarin Ardovin Nevelar Welsira'.split()
    obj='boxseals leafpans pinbowls linencaps hingerods flaxropes inkspools saltvials'.split()
    result=[]
    for i,(u,v,o) in enumerate(zip(names,other,obj,strict=True)):
        subj=f'{u} told'
        role=('manager','doctor','guard','teacher','driver','assistant','editor','cashier')[i]
        pos=f'{v} had received three {o} today.'
        neg=f'{v} had not received three {o} today.'
        s=f'{subj} the {role} that '
        alt=['assured','informed'][i%2]
        before='Before the office closed yesterday, '
        suffix=' even though the driver had signed the form last week.'
        templates={
         'noun':s+neg, 'pro':f'{subj} him that '+neg,
         'noun_pos':s+pos,'pro_pos':f'{subj} him that '+pos,
         'verb':f'{u} {alt} the {role} that '+neg,
         'reverse':f'{v} told the {role} that {u} had not received three {o} today.',
         'outer':f'{u} did not tell the {role} that '+pos,
         'noun_long':before+s+neg[:-1]+suffix,
         'pro_long':before+f'{subj} him that '+neg[:-1]+suffix,
         'passive':f'The {role} was told by {u} that '+neg,
         'rel_subject':f'{u} told the {role} that had received three {o} the news.',
         'rel_object':f'{u} told the {role} that {v} had hired the news.',
         'rel_ccomp':f'{u} told the {role} that {v} had hired that the shop was closed.',
         'rel_other':f'{u} thanked the {role} that had sent three {o} to {v}.',
         'no_that':f'{subj} the {role} '+neg,
         'quote':f'{u} said that the {role} had not received three {o} from {v}.'
        }
        result.extend(dict(id=i,kind=k,speaker=u,second=v,item=o,recipient=role,verb=alt,x=x)for k,x in templates.items())
    return result