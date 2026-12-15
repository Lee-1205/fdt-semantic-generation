"""Recalculate deterministic decoder error bounds from anonymous group sizes."""
from pathlib import Path
from hashlib import sha256
import json

def bounds(bins):
    n = partitions = minimum = mixed = affected = 0
    for counts, multiplicity in bins:
        assert counts and all(isinstance(x, int) and x > 0 for x in counts)
        assert isinstance(multiplicity, int) and multiplicity > 0
        n += multiplicity * sum(counts)
        partitions += multiplicity
        minimum += multiplicity * (sum(counts) - max(counts))
        if len(counts) > 1:
            mixed += multiplicity
            affected += multiplicity * sum(counts)
    return n, partitions, minimum, mixed, affected

def check():
    if not __debug__:
        raise RuntimeError("Run without -O")
    src = Path(__file__).with_name("partition_hist.json").read_bytes().replace(b"\r\n", b"\n")
    assert sha256(src).hexdigest() == "5f3656db39c6bdbd6a46d974b9469a2b51eb1a2faee8b2ffafa4e59fa23c2e50"
    table = json.loads(src)
    panels = table["panels"]
    expected = {
        "all": (1916,218,84,298,128), "four_plus": (1598,157,49,175,47),
        "plain": (1149,88,15,100,41), "ordinary": (929,84,12,84,41),
        "no_abstention": (1447,176,47,177,128), "long": (199,1,0,2,0)}
    assert panels.keys() == expected.keys()
    for name, item in panels.items():
        stages = item["stages"]
        v = []
        for k in ["prior","both","proj","output"]:
            r = stages[k]
            a = bounds(r["hist"])
            assert a[:3] == (item["n"],r["keys"],r["floor"])
            v.append(a[2])
            if name == "all":
                assert a[3:] == {"prior":(71,327), "both":(26,120),
                                 "proj":(69,401), "output":(69,401)}[k]
        assert v[0] >= v[1] <= v[2] == v[3]
        assert (item["n"], *v[:3], item["match"]) == expected[name]
        assert v[3] + item["match"] <= item["n"]
        print(name, "n", item["n"], "bounds", v, "matches", item["match"])
    assert sum(table["context_linf"].values()) == 581
    assert sum(table["abstentions"].values()) == 517
    print("Partition checks passed.")

if __name__ == "__main__":
    check()
