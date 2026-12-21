"""Numeric noun context for the narrow single-event grammar from V1574.
Only its auxiliary positions are skipped for sense choice. The original
event and polarity slots stay intact. Unknown frames keep their full span.
"""
def noun_indices(left, right, sites, valid, negative):
    sub, verb, obj, det = map(int, sites)
    if not (0 <= left < right and left <= obj < right):
        raise ValueError('bad sentence boundary or object')
    collapse = (valid and negative and sub == left and verb == sub + 3
                and det == verb + 1 and obj == det + 2 and right - obj in (1, 2))
    if collapse:
        return (sub, *range(verb, right)), obj - left - 2
    return tuple(range(left, right)), obj - left


def aligned_neighbors(prior, offsets, sites, packet, basis, guard):
    import numpy as np
    from separate_ed_v1585 import surround
    n = len(offsets) - 1
    if n <= 0 or len(sites) != n or len(packet['valid']) != n or len(packet['style']) != n:
        raise ValueError('row count')
    if offsets[0] != 0 or offsets[-1] != len(prior['p']) or len(prior['p']) != len(prior['pw']):
        raise ValueError('address count')
    out, indices, centers = [0], [], []
    for j, (l, r) in enumerate(zip(offsets, offsets[1:])):
        if j % 128 == 0:
            guard()
        keep, center = noun_indices(int(l), int(r), sites[j],
                                    bool(packet['valid'][j]), bool(packet['style'][j, 2]))
        assert keep[center] == sites[j, 2]
        centers.append(len(indices) + center)
        indices.extend(keep)
        out.append(len(indices))
    values = {key: prior[key][indices] for key in ('p', 'pw')}
    return surround(values, np.asarray(out), np.asarray(centers), basis, guard)
