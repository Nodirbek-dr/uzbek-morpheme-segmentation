"""Split construction for the robustness experiments.

make_splits(seed) repeats the procedure of splits.py (random split over word types and first-root-disjoint
split over groups of word types that share a first root) with another seed; seed 20261119 gives the
published splits. strict_split() removes from the training and development parts of a split every word type
that shares any root (first root or later compound part) with a test word, so that no test word shares any
root with the training data."""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import random
from collections import defaultdict
from common import components

_recs, _P, _S = components()
TYPES = {}
for r in _recs:
    t = TYPES.setdefault(r['surface'], {'golds': set(), 'roots': set()})
    t['golds'].add(r['b']); t['roots'].add(r['root'])
WORDS = sorted(TYPES)

# roots of each word type as in overlap.py: the first root, and later segments that are roots elsewhere and not affixes
_R = {r['root'] for r in _recs}
FIRST, LATER = defaultdict(set), defaultdict(set)
for r in _recs:
    FIRST[r['surface']].add(r['root'])
    for seg in r['post']:
        if seg in _R and seg not in _S:
            LATER[r['surface']].add(seg)

def all_roots(w):
    return FIRST[w] | LATER[w]

def _first_root_groups():
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry: parent[rx] = ry
    for word, t in TYPES.items():
        for root in t['roots']:
            union(('w', word), ('r', root))
    groups = defaultdict(list)
    for word in WORDS:
        groups[find(('w', word))].append(word)
    return sorted(groups.values(), key=lambda g: g[0])

GROUPS = _first_root_groups()               # 11,401 groups of word types linked by a first root
GROUP_OF = {w: i for i, g in enumerate(GROUPS) for w in g}

def make_splits(seed):
    n = len(WORDS)
    w = WORDS[:]; random.Random(seed).shuffle(w)
    a, b = round(0.8 * n), round(0.9 * n)
    rand = {'train': sorted(w[:a]), 'dev': sorted(w[a:b]), 'test': sorted(w[b:])}
    glist = [list(g) for g in GROUPS]; random.Random(seed).shuffle(glist)
    tr, dv, te = [], [], []
    for g in glist:
        if len(tr) < 0.8 * n: tr += g
        elif len(dv) < 0.1 * n: dv += g
        else: te += g
    root = {'train': sorted(tr), 'dev': sorted(dv), 'test': sorted(te)}
    return rand, root

def strict_split(sp):
    test_roots = set().union(*[all_roots(w) for w in sp['test']])
    keep = lambda ws: [w for w in ws if not (all_roots(w) & test_roots)]
    return {'train': keep(sp['train']), 'dev': keep(sp['dev']), 'test': list(sp['test'])}

def first_root_seen_share(sp):
    tr = set().union(*[FIRST[w] for w in sp['train']])
    return sum(bool(FIRST[w] & tr) for w in sp['test']) / len(sp['test'])

def any_root_seen_share(sp):
    tr = set().union(*[all_roots(w) for w in sp['train']])
    return sum(bool(all_roots(w) & tr) for w in sp['test']) / len(sp['test'])
