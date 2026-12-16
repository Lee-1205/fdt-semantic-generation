"""Standalone checks of the quantity interface. Requires PyTorch. No trained weights."""
import struct
from cardinal_ed_v724 import cardinal, english, pack, change, decode, grouped_input, permitted

def run():
    for i in range(10000):
        assert cardinal(english(i))==i==cardinal(str(i))
        if i>=1000 and 0<i%1000<100:
            form=english(i).replace("thousand ","thousand and ")
            assert cardinal(form)==cardinal(form.replace("-"," "))==i
    for s in ("Order 0017 arrived.","We paid $98 today.","This takes 4 to 8 hours."):
        assert not list(permitted(s))
    for s in ("We sold 107 cars.","We sold one hundred and seven cars."):
        assert grouped_input(s,list(permitted(s)))==("We sold 2 cars.",[2])
    # Fixture tests the graph contract only. These are not neural predictions.
    z=struct.pack("<64f",*([-0.0]*64))
    only=struct.pack("<64f",*([0.1]*64))
    people=struct.pack("<64f",*([0.2]*64))
    meta=dict(ids=[1,2,3],heads=[2,3,0],types=[10,12,0],pos=[4,10,1],question=False)
    vec=[only,z,people]
    assert pack(meta,vec,{2:76},scope=False)==(None,{})
    (q,g),a=pack(meta,vec,{2:76},scope=True)
    assert a=={1:76}
    class Fixture:
        def before(self,p,q,x,y):
            return .85 if x[0]!=-1 else .15
    for i in (76,77):
        packet=(q,change(g,76,i))
        row=decode(packet,Fixture(),{only:"only",people:"people"})
        assert row["tokens"]==["only",str(i),"people"]
    print("Cardinal rules and graph contract OK")

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    run()
