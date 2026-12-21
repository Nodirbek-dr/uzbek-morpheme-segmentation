"""Fig. 1 of the chapter: boundary F1 against tokens or segments per word on the 4,341 root-disjoint test words.

Groups differ in marker shape and fill (filled circles, open squares, grey triangles) so that they stay apart
in black-and-white print. Reads results/FINAL_NUMBERS.json and writes figures/fig1_tokenizer_alignment.png."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
F = json.loads((ROOT / 'results' / 'FINAL_NUMBERS.json').read_text(encoding='utf8'))
T = F['tokenizers']; L = T['llm_test']; seg = F['segmentation']; D = T['in_domain_noscript']

plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 8, 'legend.frameon': False, 'axes.spines.top': False,
                     'axes.spines.right': False, 'xtick.direction': 'out', 'ytick.direction': 'out',
                     'savefig.dpi': 600, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})
INK, GREY = '#111111', '#555555'
STYLE = {'llm': dict(marker='o', mfc=INK, mec=INK, ms=6.0),
         'dom': dict(marker='s', mfc='white', mec=INK, ms=6.0, mew=1.1),
         'seg': dict(marker='^', mfc='#9a9a9a', mec=INK, ms=7.0, mew=0.9)}
pts = [('llm', 'GPT-4', L['GPT-4 (cl100k_base)'], (4.72, 0.285)),
       ('llm', 'GPT-4o / GPT-5', L['GPT-4o (o200k_base)'], (3.58, 0.298)),
       ('llm', 'Llama 2', L['Llama 2 (32k SentencePiece)'], (5.05, 0.392)),
       ('llm', 'Llama 3', L['Llama 3 (128k BPE)'], (4.52, 0.392)),
       ('llm', 'Llama 4', L['Llama 4 (200k BPE)'], (3.80, 0.392)),
       ('llm', 'Tekken', L['Mistral Tekken (131k BPE)'], (4.27, 0.268)),
       ('llm', 'Gemma', L['Gemma (256k SentencePiece)'], (4.45, 0.448)),
       ('dom', 'BPE 4k', D['bpe4000_noscript'], (3.36, 0.405)),
       ('dom', 'BPE 16k', D['bpe16000_noscript'], (2.98, 0.298)),
       ('dom', 'Unigram 4k', D['unigram4000_noscript'], (4.32, 0.560)),
       ('dom', 'Unigram 16k', D['unigram16000_noscript'], (3.45, 0.560))]
sup = [('CRF', T['crf_morphs_per_word'], seg['crf']['root']['F1'], (2.47, 0.800)),
       ('CRF + root lexicon', T['crflexjk_morphs_per_word'], seg['crf_lex_jackknife']['root']['F1'], (3.10, 0.950)),
       ('BiLSTM tagger', T['bilstm_morphs_per_word'], seg['bilstm']['root']['F1'], (3.30, 0.815))]

fig, ax = plt.subplots(figsize=(4.6, 3.3))
gold = T['gold_morphs_per_word_test']
ax.axvline(gold, color=GREY, linewidth=0.9, linestyle=(0, (4, 2)), zorder=1)
ax.text(gold + 0.06, 0.685, f'gold segmentation:\n{gold:.2f} morphemes per word', color=INK, fontsize=8, va='center', ha='left')
lead = dict(arrowstyle='-', color=GREY, linewidth=0.6, shrinkA=0, shrinkB=3.5)
box = dict(boxstyle='square,pad=0.1', fc='white', ec='none')
def mark(g, x, y): ax.plot(x, y, linestyle='none', zorder=3, **STYLE[g])
def label(t, x, y, pos): ax.annotate(t, (x, y), xytext=pos, textcoords='data', ha='center', va='center', fontsize=8, color=INK, zorder=4, bbox=box, arrowprops=lead)
for g, lab, r, pos in pts: mark(g, r['fertility'], r['F1']); label(lab, r['fertility'], r['F1'], pos)
for lab, x, y, pos in sup: mark('seg', x, y); label(lab, x, y, pos)
ax.set_xlim(2.3, 5.35); ax.set_ylim(0.24, 0.98)
ax.set_xlabel('Tokens or segments per word'); ax.set_ylabel('Boundary F1 against gold morphemes')
handles = [Line2D([], [], linestyle='none', **STYLE[k]) for k in ('llm', 'dom', 'seg')]
ax.legend(handles, ['LLM tokenizers', 'In-domain subword models', 'Supervised segmenters'], loc='upper right', handletextpad=0.3, borderaxespad=0.2)
fig.savefig(ROOT / 'figures' / 'fig1_tokenizer_alignment.png')
plt.close(fig)
