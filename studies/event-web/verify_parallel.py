"""Recompute paired scores from text-free histograms. Python 3.10+."""
import json
from pathlib import Path

def verify():
    data=json.loads(Path(__file__).with_name("parallel.json").read_text(encoding="utf8"))
    rows=[dict(zip(data["columns"],r,strict=True)) for r in data["histogram"]]
    assert all(d["frequency"]>0 for d in rows)
    expected={"all":(3329,45293,13281,35255,72,379),
              "strict":(550,5757,1455,4279,0,37),
              "held":(269,3727,1095,2790,5,26),
              "strict+held":(48,515,140,381,0,1),
              "long":(519,17284,4890,13055,0,0)}
    for group in [*expected,"arg_subset"]:
        selected=[d for d in rows if group=="all" or all(d[k] for k in group.split("+"))]
        def count(k):
            return sum(d["frequency"]*(1 if k=="n" else d[k]) for d in selected)
        for d in selected:
            for prefix in ("710_","713_"):
                assert 0<=d[prefix+"las"]<=d["arcs"]
                assert d[prefix+"raw_joint"]==int(all(d[prefix+x] for x in ("raw_all","words","question")))
        values=tuple(map(count,("n","arcs","710_las","713_las","710_raw_joint","713_raw_joint")))
        print(group,values)
        if group in expected:
            assert values==expected[group]
        else:
            assert (values[0],count("713_raw_all"),count("713_words"),values[-1])==(53,5,9,2)
    t=data["argument_pairs"]
    assert (sum(t.values()),t["10"]+t["11"],t["01"]+t["11"],t["01"],t["10"])==(54,5,37,33,1)
    assert (data["interventions"]["bound_exact"],data["interventions"]["bound"])==(101,102)
    print("OK: aggregate counts only. Weights and sentences excluded.")

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    verify()
