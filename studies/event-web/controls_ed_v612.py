from controls_ed_v611 import auxiliary as previous
def auxiliary():
    out=previous()
    for i,name in enumerate(('Ben','Linda','Bill','Nancy','Laura','Phil','Jane','Carl')):
        n=6015+123*i
        for kind,x in [
           ('test_decimal',f'{name} charged us ${n:,}.48 for a ticket.'),
           ('test_other',f'The bank sent £{n:,}.05 to {name}.'),
           ('test_from',f'The price changed from €{n:,} to €{n-400:,}.'),
           ('test_up',f'The price changed from €{n-400:,} to €{n:,}.'),
           ('test_coord',f'{name} paid ${n+423:,} and ${n:,}.'),
           ('test_neg',f'The balance fell to -${n:,}.60.'),
           ('test_ref',f'Please check account number {100000+n}.'),
           ('test_date',f'The meeting ended at 12:{11+i} on 12/{11+i}/2024.')]:
            out.append(dict(kind=kind,x=x,block=8+i))
    return out
