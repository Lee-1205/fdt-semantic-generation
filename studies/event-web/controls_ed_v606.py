def auxiliary():
    rows=[]
    for j,a in enumerate(('Maria','Robin','Alex','Jill','Jane','Kim','Rose','Anthony')):
        noun=('phones','bottles','flowers','cameras','notes','letters','tables','cups')[j]
        for kind,text in [
            ('value',f'{a} bought {12+j} {noun} yesterday.'),
            ('value_up',f'{a} bought {72+j} {noun} yesterday.'),
            ('usd',f'{a} paid ${21+j}.75 for the {noun}.'),
            ('usd_other',f'{a} paid ${101+j}.25 for the {noun}.'),
            ('pct',f'{a} sold {10+j}% of the {noun}.'),
            ('comma',f'{a} paid ${1+j},325 for the {noun}.'),
            ('ask',f'Did {a} buy the {noun} yesterday?'),
            ('state',f'{a} did buy the {noun} yesterday.'),
            ('code',f'The code is {113+j}.'),
            ('pin',f'The PIN is 0{611+j}.'),
            ('account',f'The account number is {11133122+j}.'),
            ('ref',f'Order {1700+j} arrived yesterday.'),
            ('time',f'{a} paid for the {noun} at 09:{10+j}.'),
            ('date',f'{a} paid for the {noun} on 10/{10+j}/2026.'),
            ('serial',f'{a} reported KX-{888+j}.'),
            ('negative',f'The balance is -${33+j}.15.')]:
            rows.append(dict(block=j,kind=kind,x=text))
    return rows
