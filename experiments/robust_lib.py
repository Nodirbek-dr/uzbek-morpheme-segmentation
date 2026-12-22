"""Segmenters of the chapter as functions of a split, for the robustness experiments.

Every system uses the settings of the chapter: affix stripping with the minimal stem length m chosen on the
development part among 2 to 5; Morfessor Baseline with corpus weight 1.0; the CRF with c1 = 0, c2 = 0.3 and
150 L-BFGS iterations; the CRF with root-lexicon features (full training lexicon, or jackknifed over five root
folds); the BiLSTM tagger with 2 layers, 128 units per direction and dropout 0.3. The code of each system is
the code of baselines.py, crf.py, crf_lex.py, crf_lexjk.py and bilstm.py."""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import random
import numpy as np
from collections import defaultdict
from common import graphemes, components, build_affix_sets, load_affix_forms
from evalu import evaluate, counts, SPLITS
import crf as CRF
from crf_lex import feats_lex, lexicon
import sklearn_crfsuite

# ---------- affix stripping (baselines.py) ----------
_P, _S = build_affix_sets(load_affix_forms())
_SUFg = sorted({graphemes(s)[0] for s in _S}, key=len, reverse=True)
_PREg = sorted({graphemes(p)[0] for p in _P}, key=len, reverse=True)
_VOW = set('aeiouö')
_hv = lambda x: any(c in _VOW for c in x)

def affix_strip(w, m):
    g, st = graphemes(w); end = len(g); bs = []
    while True:
        for s in _SUFg:
            if end - len(s) >= m and g[:end].endswith(s) and _hv(g[:end - len(s)]):
                end -= len(s); bs.append(end); break
        else:
            break
    for p in _PREg:
        if g.startswith(p) and end - len(p) >= m and _hv(g[len(p):end]):
            bs.append(len(p)); break
    return {st[i] for i in bs if 0 < i < len(g)}

def run_affix(sp):
    dev = {m: evaluate({w: affix_strip(w, m) for w in sp['dev']}, sp['dev'])['F1'] for m in (2, 3, 4, 5)}
    m = max(dev, key=dev.get)
    return {w: sorted(affix_strip(w, m)) for w in sp['test']}, {'m': m}

# ---------- Morfessor Baseline (baselines_lib.py) ----------
def run_morfessor(sp, cw=1.0):
    from baselines_lib import train_morf, morf_pred
    model = train_morf(sp['train'], cw)
    return {w: sorted(morf_pred(model, w)) for w in sp['test']}, {'cw': cw}

# ---------- CRF (crf.py) ----------
def run_crf(sp):
    m = CRF.train(sp['train'], 0.0, 0.3)
    return CRF.predict(m, sp['test']), {}

def _crf_lex_predict(m, ws, L):
    out = {}
    for w, y in zip(ws, m.predict([feats_lex(graphemes(w)[0], L) for w in ws])):
        st = graphemes(w)[1]; out[w] = sorted(st[i] for i, t in enumerate(y) if t == '1' and i > 0)
    return out

def run_crf_lex_full(sp):
    L = lexicon(sp['train'])
    m = sklearn_crfsuite.CRF(algorithm='lbfgs', c1=0.0, c2=0.3, max_iterations=150, all_possible_transitions=True)
    m.fit([feats_lex(graphemes(w)[0], L) for w in sp['train']], [CRF.labels(w) for w in sp['train']])
    return _crf_lex_predict(m, sp['test'], L), {'lexicon': 'full'}

_recs, _, _ = components()
_roots_of = defaultdict(set)
for r in _recs: _roots_of[r['surface']].add(graphemes(r['root'])[0])

def run_crf_lex_jk(sp):
    train = sp['train']
    allroots = sorted({x for w in train for x in _roots_of[w]}); random.Random(5).shuffle(allroots)
    fold_of_root = {x: i % 5 for i, x in enumerate(allroots)}
    fold = {w: fold_of_root[min(_roots_of[w])] for w in train}
    L_full = {x for w in train for x in _roots_of[w] if len(x) >= 3}
    L_fold = {k: {x for w in train if fold[w] != k for x in _roots_of[w] if len(x) >= 3} for k in range(5)}
    X = [feats_lex(graphemes(w)[0], L_fold[fold[w]]) for w in train]; Y = [CRF.labels(w) for w in train]
    m = sklearn_crfsuite.CRF(algorithm='lbfgs', c1=0.0, c2=0.3, max_iterations=150, all_possible_transitions=True); m.fit(X, Y)
    return _crf_lex_predict(m, sp['test'], L_full), {'lexicon': 'jackknife'}

# ---------- BiLSTM tagger (bilstm.py) ----------
def run_bilstm(sp, name, seed, H=128, L=2, rate=0.3):
    import bilstm as B
    SPLITS[name] = sp                      # bilstm.train looks the split up by name in the shared SPLITS dict
    p, probs_fn, vocab, info = B.train(name, H, L, rate, seed, log=False)
    pr = B.predict(p, probs_fn, B.encode(sp['test'], vocab))
    return {w: sorted(v) for w, v in pr.items()}, {'seed': seed, 'best_epoch': info['best_epoch'], 'best_dev_F1': info['best_dev_F1']}

# ---------- scores ----------
def score(pred, ws):
    e = evaluate({w: set(v) for w, v in pred.items()}, ws)
    return {k: e[k] for k in ('P', 'R', 'F1', 'acc', 'tp', 'fp', 'fn', 'n')}

def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn)

def grouped_ci(pred, ws, group_of, B=1000, seed=7):
    """95% interval of F1 and word accuracy from resampling whole first-root groups of test words."""
    rows = np.array(counts({w: set(v) for w, v in pred.items()}, ws), dtype=np.int64)
    gid = np.array([group_of[w] for w in ws]); ug, inv = np.unique(gid, return_inverse=True)
    G = np.zeros((len(ug), 5), dtype=np.int64); np.add.at(G[:, :4], inv, rows); np.add.at(G[:, 4], inv, 1)
    rng = np.random.default_rng(seed); F, A = [], []
    for _ in range(B):
        s = G[rng.integers(0, len(ug), len(ug))].sum(axis=0)
        F.append(f1(s[0], s[1], s[2])); A.append(s[3] / s[4])
    return {'F1_ci': [float(np.percentile(F, 2.5)), float(np.percentile(F, 97.5))],
            'acc_ci': [float(np.percentile(A, 2.5)), float(np.percentile(A, 97.5))], 'groups': int(len(ug)), 'B': B}
