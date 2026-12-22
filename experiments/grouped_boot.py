"""Grouped (cluster) bootstrap: the same tests as paired_boot.py and the confidence intervals of Table 2,
but resampling whole groups of test words that share a first root (the 11,401 groups of splits.py) instead of
single words, so that words built on one root are not treated as independent observations."""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = str(ROOT / 'results')
sys.path.insert(0, str(HERE))
import json
import numpy as np
from evalu import SPLITS, counts
from split_lib import GROUP_OF

B, SEED = 10000, 7
def f1(tp, fp, fn): return 2 * tp / (2 * tp + fp + fn)

def group_sums(pred, ws):
    rows = np.array(counts(pred, ws), dtype=np.int64)            # tp, fp, fn, exact per word
    gid = np.array([GROUP_OF[w] for w in ws]); ug, inv = np.unique(gid, return_inverse=True)
    G = np.zeros((len(ug), 5), dtype=np.int64); np.add.at(G[:, :4], inv, rows); np.add.at(G[:, 4], inv, 1)
    return G                                                      # tp, fp, fn, exact, words per group

def resample(G, rng):
    idx = rng.integers(0, len(G), size=(B, len(G)))
    return idx

def ci(pred, ws):
    G = group_sums(pred, ws); idx = resample(G, np.random.default_rng(SEED)); F, A = [], []
    for k in range(0, B, 1000):
        s = G[idx[k:k + 1000]].sum(axis=1)
        F.append(f1(s[:, 0], s[:, 1], s[:, 2])); A.append(s[:, 3] / s[:, 4])
    F, A = np.concatenate(F), np.concatenate(A); t = G.sum(axis=0)
    return {'F1': float(f1(*t[:3])), 'F1_ci': [float(np.percentile(F, 2.5)), float(np.percentile(F, 97.5))],
            'acc': float(t[3] / t[4]), 'acc_ci': [float(np.percentile(A, 2.5)), float(np.percentile(A, 97.5))],
            'groups': int(len(G)), 'words': int(t[4]), 'B': B}

def compare(pa, pb, ws):
    Ga, Gb = group_sums(pa, ws), group_sums(pb, ws); idx = resample(Ga, np.random.default_rng(SEED)); dF, dA = [], []
    for k in range(0, B, 1000):
        sa, sb = Ga[idx[k:k + 1000]].sum(axis=1), Gb[idx[k:k + 1000]].sum(axis=1)
        dF.append(f1(sa[:, 0], sa[:, 1], sa[:, 2]) - f1(sb[:, 0], sb[:, 1], sb[:, 2])); dA.append((sa[:, 3] - sb[:, 3]) / sa[:, 4])
    dF, dA = np.concatenate(dF), np.concatenate(dA); ta, tb = Ga.sum(axis=0), Gb.sum(axis=0)
    p = lambda d: float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return {'dF1': float(f1(*ta[:3]) - f1(*tb[:3])), 'dF1_ci': [float(np.percentile(dF, 2.5)), float(np.percentile(dF, 97.5))], 'p_F1': p(dF),
            'dAcc': float((ta[3] - tb[3]) / ta[4]), 'dAcc_ci': [float(np.percentile(dA, 2.5)), float(np.percentile(dA, 97.5))], 'p_acc': p(dA),
            'groups': int(len(Ga)), 'B': B}

if __name__ == '__main__':
    M = json.load(open(RESULTS + '/res_bilstm_main.json'))
    load = lambda f: {w: set(v) for w, v in json.load(open(RESULTS + '/' + f, encoding='utf8')).items()}
    Bp = json.load(open(RESULTS + '/pred_baselines.json', encoding='utf8'))
    out = {'ci': {}, 'paired': {}}
    for split in ('random', 'root'):
        ws = SPLITS[split]['test']; lex = 'CRF+lexJK' if split == 'root' else 'CRF+lex'
        S = {'Affix': {w: set(v) for w, v in Bp['affix_' + split].items()},
             'Morfessor': {w: set(v) for w, v in Bp['morfessor_' + split].items()},
             'CRF': load(f'pred_crf_{split}.json'),
             lex: load('pred_crflexjk_root.json' if split == 'root' else 'pred_crflex_random.json')}
        for i, f in enumerate(M['preds_' + split]): S[f'BiLSTM seed{i + 1}'] = load(f)
        for name, pr in S.items():
            r = ci(pr, ws); out['ci'][f'{split}|{name}'] = r
            print(f"{split:6} {name:14} F1={r['F1']:.4f} CI [{r['F1_ci'][0]:.4f}, {r['F1_ci'][1]:.4f}]  Acc={100*r['acc']:.1f} CI [{100*r['acc_ci'][0]:.1f}, {100*r['acc_ci'][1]:.1f}]  groups={r['groups']}", flush=True)
        pairs = [(lex, 'CRF')] + [(f'BiLSTM seed{i + 1}', b) for i in range(3) for b in ('CRF', lex)]
        for a, b in pairs:
            r = compare(S[a], S[b], ws); out['paired'][f'{split}|{a} - {b}'] = r
            print(f"{split:6} {a:14} - {b:10} dF1={r['dF1']:+.4f} CI [{r['dF1_ci'][0]:+.4f}, {r['dF1_ci'][1]:+.4f}] p={r['p_F1']:.4f} | dAcc={100*r['dAcc']:+.2f} p={r['p_acc']:.4f}", flush=True)
    json.dump(out, open(RESULTS + '/res_grouped_bootstrap.json', 'w'), indent=1)
