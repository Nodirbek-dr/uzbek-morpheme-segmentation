"""Robustness to the choice of split: the random and first-root-disjoint splits are rebuilt with five further
seeds by the procedure of splits.py, and affix stripping, the CRF, the CRF with root-lexicon features (full
lexicon on random splits, jackknifed on root-disjoint splits) and the BiLSTM tagger (one model seed, 20261119)
are retrained and scored on each test part. Seed 20261119 reproduces the published splits, whose scores are
taken from the saved predictions. Results are written after every run to results/res_repeated_splits.json.

usage: python repeated_splits.py [seed ...]"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = str(ROOT / 'results')
sys.path.insert(0, str(HERE))
import json, time, os, statistics
from evalu import SPLITS
from split_lib import make_splits, first_root_seen_share
import robust_lib as RL

SEEDS = [int(x) for x in sys.argv[1:]] or [20261120, 20261121, 20261122, 20261123, 20261124]
out_path = RESULTS + '/res_repeated_splits.json'
out = json.load(open(out_path)) if os.path.exists(out_path) else {'runs': {}}

# the published splits (seed 20261119): check that make_splits reproduces them, then score the saved predictions
r0, s0 = make_splits(20261119)
assert r0 == SPLITS['random'] and s0 == SPLITS['root'], 'make_splits does not reproduce the published splits'
load = lambda f: json.load(open(RESULTS + '/' + f, encoding='utf8'))
B = load('pred_baselines.json'); M = load('res_bilstm_main.json')
pub = {'random': {'affix': B['affix_random'], 'crf': load('pred_crf_random.json'), 'crf_lex': load('pred_crflex_random.json'),
                  'bilstm': load(M['preds_random'][0])},
       'root': {'affix': B['affix_root'], 'crf': load('pred_crf_root.json'), 'crf_lex': load('pred_crflexjk_root.json'),
                'bilstm': load(M['preds_root'][0])}}
for kind, sp in (('random', r0), ('root', s0)):
    key = f'20261119|{kind}'
    out['runs'][key] = {name: RL.score(p, sp['test']) for name, p in pub[kind].items()}
    out['runs'][key]['first_root_seen'] = first_root_seen_share(sp); out['runs'][key]['n_test'] = len(sp['test'])
json.dump(out, open(out_path, 'w'), indent=1)

for seed in SEEDS:
    rand, root = make_splits(seed)
    for kind, sp in (('random', rand), ('root', root)):
        key = f'{seed}|{kind}'; res = out['runs'].get(key, {})
        res['first_root_seen'] = first_root_seen_share(sp); res['n_test'] = len(sp['test'])
        res['sizes'] = {k: len(v) for k, v in sp.items()}
        jobs = [('affix', lambda: RL.run_affix(sp)), ('crf', lambda: RL.run_crf(sp)),
                ('crf_lex', lambda: RL.run_crf_lex_full(sp) if kind == 'random' else RL.run_crf_lex_jk(sp)),
                ('bilstm', lambda: RL.run_bilstm(sp, f'rep{seed}_{kind}', 20261119))]
        for name, fn in jobs:
            if name in res: continue
            t0 = time.time(); pred, info = fn()
            res[name] = RL.score(pred, sp['test']); res[name].update(info); res[name]['sec'] = time.time() - t0
            out['runs'][key] = res; json.dump(out, open(out_path, 'w'), indent=1)
            print(key, name, round(res[name]['F1'], 4), round(100 * res[name]['acc'], 1), f"{res[name]['sec']:.0f}s", flush=True)

# summary over all seeds present
summ = {}
for kind in ('random', 'root'):
    keys = [k for k in out['runs'] if k.endswith('|' + kind)]
    for name in ('affix', 'crf', 'crf_lex', 'bilstm'):
        F = [out['runs'][k][name]['F1'] for k in keys if name in out['runs'][k]]
        A = [out['runs'][k][name]['acc'] for k in keys if name in out['runs'][k]]
        if F:
            summ[f'{kind}|{name}'] = {'n_splits': len(F), 'F1_mean': statistics.mean(F), 'F1_sd': statistics.stdev(F) if len(F) > 1 else 0.0,
                                      'F1_min': min(F), 'F1_max': max(F), 'acc_mean': statistics.mean(A),
                                      'acc_sd': statistics.stdev(A) if len(A) > 1 else 0.0, 'acc_min': min(A), 'acc_max': max(A)}
for name in ('affix', 'crf', 'crf_lex', 'bilstm'):
    gaps = []
    for k in out['runs']:
        if k.endswith('|random'):
            s = k.split('|')[0]; kr = f'{s}|root'
            if kr in out['runs'] and name in out['runs'][k] and name in out['runs'][kr]:
                gaps.append(out['runs'][k][name]['acc'] - out['runs'][kr][name]['acc'])
    if gaps: summ[f'gap_acc|{name}'] = {'n': len(gaps), 'mean': statistics.mean(gaps), 'min': min(gaps), 'max': max(gaps)}
out['summary'] = summ
json.dump(out, open(out_path, 'w'), indent=1)
print(json.dumps(summ, indent=1), flush=True)
