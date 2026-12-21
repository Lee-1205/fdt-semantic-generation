"""Synthetic indices only. No model or archive reads."""
from aligned_ed_v1599 import noun_indices

def test_boundaries():
    checks = 0
    for start in [0, 3, 17, 687, 1000000]:
        for tail in [0, 1]:
            for negative in [False, True]:
                v = start + 1 + 2 * int(negative)
                site = (start, v, v + 3, v + 1)
                end = v + 4 + tail
                keep, center = noun_indices(start, end, site, True, negative)
                assert keep == (start, *range(v, end)) and center == 4
                assert keep[center] == site[2] and keep[0] >= start and keep[-1] < end
                assert noun_indices(start, end, site, False, negative)[0] == tuple(range(start, end))
                assert noun_indices(start, end + 2, site, True, negative)[0] == tuple(range(start, end+2))
                assert noun_indices(start, end, site, True, not negative)[0] == tuple(range(start, end))
                checks += 1
    for bad in (-1, 4, 12):
        try:
            noun_indices(5, 12, (5, 8, bad, 9), True, True)
        except ValueError:
            checks += 1
        else:
            raise AssertionError('cross-sentence address')
    return checks

if __name__ == '__main__':
    assert __debug__
    print('Index-only cases', test_boundaries())
