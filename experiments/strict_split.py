"""Strict root-disjoint evaluation: the test part of the root-disjoint split is kept, and every training or
development word type that shares any root with a test word (its first root or a later compound part) is
removed, so that no test word shares any root with the training data. All segmenters are retrained on the
reduced training part with the settings of the chapter (the BiLSTM with three seeds) and scored on the same
4,341 test words.

usage: python strict_split.py [systems...]   (default: affix morfessor crf crf_lex_jk bilstm)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = str(ROOT / 'results')
sys.path.insert(0, str(HERE))
import json, time, os
from evalu import SPLITS
from split_lib import strict_split, first_root_seen_share, any_root_seen_share, GROUP_OF
import robust_lib as RL

systems = sys.argv[1:] or ['affix', 'morfessor', 'crf', 'crf_lex_jk', 'bilstm']
base = SPLITS['root']
st = strict_split(base)
json.dump(st, open(str(ROOT / 'benchmark' / 'strict_split.json'), 'w', encoding='utf8'), ensure_ascii=False)
out_path = RESULTS + '/res_strict_split.json'
out = json.load(open(out_path)) if os.path.exists(out_path) else {}
out['sizes'] = {'train': len(st['train']), 'dev': len(st['dev']), 'test': len(st['test']),
                'removed_train': len(base['train']) - len(st['train']), 'removed_dev': len(base['dev']) - len(st['dev'])}
out['test_first_root_in_train'] = first_root_seen_share(st)
out['test_any_root_in_train'] = any_root_seen_share(st)
out['base_test_any_root_in_train'] = any_root_seen_share(base)
print(json.dumps(out['sizes']), 'any-root overlap', out['test_any_root_in_train'], 'base', out['base_test_any_root_in_train'], flush=True)

def record(name, pred, info, t0):
    res = RL.score(pred, st['test']); res.update(RL.grouped_ci(pred, st['test'], GROUP_OF)); res.update(info)
    res['sec'] = time.time() - t0; out[name] = res
    json.dump(pred, open(RESULTS + f'/pred_strict_{name}.json', 'w', encoding='utf8'), ensure_ascii=False)
    json.dump(out, open(out_path, 'w'), indent=1)
    print(name, json.dumps({k: res[k] for k in ('P', 'R', 'F1', 'acc', 'F1_ci', 'sec')}), flush=True)

for s in systems:
    t0 = time.time()
    if s == 'affix': record('affix', *RL.run_affix(st), t0)
    elif s == 'morfessor': record('morfessor', *RL.run_morfessor(st), t0)
    elif s == 'crf': record('crf', *RL.run_crf(st), t0)
    elif s == 'crf_lex_jk': record('crf_lex_jk', *RL.run_crf_lex_jk(st), t0)
    elif s == 'bilstm':
        for i, seed in enumerate((20261119, 20261120, 20261121)):
            t0 = time.time(); record(f'bilstm_seed{i + 1}', *RL.run_bilstm(st, 'strict', seed), t0)
        runs = [out[f'bilstm_seed{i + 1}'] for i in range(3)]
        out['bilstm_mean'] = {m: sum(r[m] for r in runs) / 3 for m in ('P', 'R', 'F1', 'acc')}
        out['bilstm_range_F1'] = [min(r['F1'] for r in runs), max(r['F1'] for r in runs)]
        json.dump(out, open(out_path, 'w'), indent=1)
        print('bilstm mean', json.dumps(out['bilstm_mean']), flush=True)
print('done', flush=True)
