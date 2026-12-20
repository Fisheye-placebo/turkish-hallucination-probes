# Do hallucination probes transfer from English to Turkish in small, quantized LLMs?

A small, fully reproducible study on a consumer laptop GPU (RTX 4060, 8 GB).

**Question.** A linear probe trained on a model's hidden states can often tell whether the model's
answer is correct or made up. Nearly all of this work is in English and on full-precision models.
Does the signal exist in **Turkish**, does a probe trained on **English** work on Turkish without
any Turkish labels, and does it survive **4-bit quantization**, the way small models are actually
run on consumer hardware?

**Short answer** (Qwen2.5-1.5B/3B-Instruct, fp16 and 4-bit NF4, 553 parallel questions per language):

1. **Turkish probes clearly beat the model's own confidence.** A probe trained on Turkish data reaches
   within-type AUROC 0.89–0.93. The model's mean token log-probability reaches 0.71–0.80.
   That is +0.11 to +0.19 in all four model/precision settings, with non-overlapping 95% intervals.
   This holds when the probe is tested only on countries it has never seen.
2. **The hidden state already contains the model's confidence, and more.** Adding the log-probability
   to the probe gains nothing (+0.003 to +0.007, intervals include 0), while the probe beats the
   log-probability by +0.10 to +0.18 with intervals above 0.
3. **About 50 Turkish labels are enough.** A probe trained on 50 labelled Turkish answers already
   beats the log-prob baseline in all four settings. Adding English data helps only below that.
4. **4-bit quantization does not hurt the probes.** Turkish probe scores are as high or higher at 4-bit
   in both models.
5. **English-to-Turkish transfer works, but it is not a free win.** A probe trained only on English
   scores 0.69–0.85 on Turkish, well above chance. It beats the log-prob baseline in 3 of 4
   settings, but those intervals overlap with the baseline, and in one setting (1.5B, 4-bit) the
   transferred probe is *below* the baseline. Transfer is also sensitive to which layer is used, and
   its probabilities are overconfident on Turkish.
6. **The signal is at the answer, not the question.** Probes on the last prompt token (before the
   model answers) are weaker than the log-prob baseline, and transfer there is close to chance.

Cross-lingual transfer of hidden-state hallucination probes has been studied for other languages
(see Related work). In a literature check (December 2026) I did not find work that tests
English-to-Turkish transfer of such probes, or that tests transfer on small 4-bit models.

---

## Setup

### Models and precision
| Model | Layers | Precision |
|---|---|---|
| [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | 28 (+ embeddings) | fp16, 4-bit NF4 (bitsandbytes) |
| [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | 36 (+ embeddings) | fp16, 4-bit NF4 (bitsandbytes) |

Greedy decoding, max 16 new tokens, a system prompt asking for a short answer, and three
unrelated few-shot examples ("Who wrote 1984?" → "George Orwell") in the same language as the question.

### Data: 553 parallel geography questions
Built from [mledoze/countries](https://github.com/mledoze/countries) by `build_dataset.py`.
Each question exists in English and Turkish, so both languages are scored on exactly the same facts.

| Type | n | Example (EN / TR) |
|---|---|---|
| continent | 189 | On which continent is France located? / Fransa hangi kıtada yer alır? |
| capital | 183 | What is the capital of France? / Fransa ülkesinin başkenti neresidir? |
| phone | 181 | What is the international calling code of France? / Fransa ülkesinin uluslararası telefon kodu nedir? |

UN members only. Turkish exonyms for capitals (Moskova, Viyana, ...) were added by hand. Questions
whose answer appears in the question itself ("capital of Luxembourg") were dropped (11 questions).
Small +1-zone island states were left out of the phone questions.

I first tried MKQA, but small models scored close to 0% on it, and several Turkish translations
were wrong. A controlled set where the model knows some answers and invents others is a better
fit for this question.

### Labels
An answer is correct if its first line contains a gold answer as a whole word, after Turkish-aware
normalization (İ/ı handling, diacritic folding, apostrophes split off so "Ankara'dır" matches "Ankara").
Calling codes accept `+90`, `90`, `0090`, `011 90`, but not a full phone number. Both English and
Turkish forms of an answer are accepted in both languages.

I checked the labels by hand and fixed the rules where they were wrong (00-prefixed codes,
`1-800-...` numbers, spellings like "Europa", Unicode digits such as `22６`). `relabel.py` applies
the final rules to saved runs. Every model answer and its label is in
[`results/generations/`](results/generations), so each label can be checked.

Accuracy:

| Model | Precision | EN accuracy | TR accuracy |
|---|---|---|---|
| Qwen2.5-1.5B | fp16 | 0.875 | 0.387 |
| Qwen2.5-1.5B | 4-bit | 0.740 | 0.286 |
| Qwen2.5-3B | fp16 | 0.948 | 0.653 |
| Qwen2.5-3B | 4-bit | 0.904 | 0.530 |

The same models know far less in Turkish, so there are many Turkish hallucinations to detect.

### Probes
For every layer, a logistic regression (`C=0.05`, standardized inputs) on the hidden state at:
- `a`: the last token of the generated answer
- `q`: the last prompt token, before the model answers

| Setting | Train | Test |
|---|---|---|
| EN-CV | English | English (5-fold CV) |
| TR-CV | Turkish | Turkish (5-fold CV) |
| **EN→TR** | all English | all Turkish (no Turkish labels used) |
| EN→TR (centered) | all English | all Turkish, standardized with Turkish mean/std (label-free) |
| Control | Turkish, labels permuted within each question type | Turkish (5-fold CV) |

**Baseline:** the model's mean token log-probability of its own answer.

### Why "within-type" AUROC
Question type alone predicts correctness. In English, a score that only knows the question type
reaches AUROC 0.64–0.88, because continent questions are almost always right and phone questions
often wrong. A probe could score well just by recognizing the type. So every number below is
**within-type AUROC**: AUROC computed separately inside each question type, then averaged. Only types
with at least 15 correct and 15 wrong answers count. With this metric, the type-only score is exactly 0.5.

Layer selection: for each model/precision, the reported layer is the one with the best **English**
within-type AUROC. The Turkish numbers are therefore not tuned on Turkish data. Intervals are 95%
bootstrap intervals, resampled within each type (1000 resamples).

---

## Results

### Main table: Turkish, last answer token, within-type AUROC

| Model | Precision | Layer | TR baseline (log-prob) | **TR-CV** | **EN→TR** | EN→TR (centered) | Control |
|---|---|---|---|---|---|---|---|
| 1.5B | fp16 | 16 | 0.708 [0.67–0.75] | **0.894** [0.86–0.92] | 0.785 [0.74–0.82] | 0.781 [0.74–0.82] | 0.487 [0.44–0.54] |
| 1.5B | 4-bit | 15 | 0.773 [0.73–0.82] | **0.912** [0.88–0.94] | 0.687 [0.64–0.73] | 0.701 [0.66–0.74] | 0.501 [0.44–0.56] |
| 3B | fp16 | 23 | 0.797 [0.76–0.84] | **0.903** [0.87–0.93] | 0.847 [0.81–0.88] | 0.842 [0.81–0.88] | 0.529 [0.48–0.58] |
| 3B | 4-bit | 25 | 0.747 [0.71–0.79] | **0.933** [0.91–0.95] | 0.790 [0.75–0.82] | 0.794 [0.76–0.83] | 0.507 [0.46–0.56] |

![Qwen2.5-1.5B, answer token](figures/Qwen2.5-1.5B-Instruct_probe_a.png)
![Qwen2.5-3B, answer token](figures/Qwen2.5-3B-Instruct_probe_a.png)

What the curves show:
- **TR-CV (orange)** rises in the middle layers and stays above the log-prob baseline (dashed) from
  there to the last layer, in all four panels.
- **EN→TR (green)** follows the same shape, a little lower. The label-free "centered" correction
  (red) changes almost nothing, so the English probe direction seems to carry over without a large
  shift between languages.
- **The layer choice matters for transfer.** For 1.5B 4-bit, the English-chosen layer (15) gives
  0.687, while layers 11–14 give 0.83–0.86. For 3B 4-bit, layers 18–30 all give 0.79–0.83. I report
  the English-chosen layer rather than the best one.
- **Control (purple)** stays between 0.42 and 0.58 across all layers.

### Robustness check: unseen countries
Each country has up to three questions (continent, capital, calling code). With ordinary
cross-validation, a probe can be trained on the capital question about a country and tested on the
calling-code question about the same country. It could then partly learn "the model does not know
this country" instead of a general error signal. To rule this out, `probe.py --group-by-country`
keeps every question about a country on the same side of each split. In the EN→TR setting, the
probe is also never trained on English questions about the countries it is tested on in Turkish.

| Model | Precision | Layer | TR baseline | TR-CV | EN→TR | Control |
|---|---|---|---|---|---|---|
| 1.5B | fp16 | 16 | 0.708 [0.67–0.75] | **0.889** [0.86–0.92] | 0.754 [0.71–0.80] | 0.519 [0.47–0.57] |
| 1.5B | 4-bit | 18 | 0.773 [0.73–0.82] | **0.900** [0.87–0.93] | 0.719 [0.67–0.76] | 0.522 [0.46–0.58] |
| 3B | fp16 | 23 | 0.797 [0.76–0.84] | **0.902** [0.87–0.93] | 0.824 [0.79–0.86] | 0.450 [0.40–0.50] |
| 3B | 4-bit | 19 | 0.747 [0.71–0.79] | **0.924** [0.90–0.95] | 0.817 [0.78–0.85] | 0.528 [0.48–0.58] |

The Turkish probe loses at most 0.012 AUROC, so the main result is not driven by country identity.
Transfer changes by -0.03 to +0.03 (partly because a different layer is chosen) and the picture is the
same as before: above the baseline in three settings with overlapping intervals, below it for
1.5B 4-bit. Results: `results/*_probe_results_grouped.csv`. Plots:
[1.5B](figures/Qwen2.5-1.5B-Instruct_grouped_probe_a.png), [3B](figures/Qwen2.5-3B-Instruct_grouped_probe_a.png).

### What the probe adds beyond the model's own confidence
`analyze.py` runs these checks on the saved runs (Turkish, unseen-country splits, layer chosen on
English). "Combined" is a second-level logistic regression on the probe score and the log-probability.

| Model | Precision | Layer | Log-prob | Probe | Combined | Probe − log-prob (paired 95% CI) |
|---|---|---|---|---|---|---|
| 1.5B | fp16 | 16 | 0.708 [0.67–0.75] | 0.889 [0.86–0.92] | 0.897 | +0.182 [+0.13, +0.23] |
| 1.5B | 4-bit | 18 | 0.773 [0.73–0.82] | 0.900 [0.87–0.93] | 0.908 | +0.127 [+0.08, +0.17] |
| 3B | fp16 | 23 | 0.797 [0.76–0.84] | 0.902 [0.87–0.93] | 0.906 | +0.105 [+0.07, +0.14] |
| 3B | 4-bit | 19 | 0.747 [0.71–0.79] | 0.924 [0.90–0.95] | 0.928 | +0.175 [+0.13, +0.22] |

- **Combined − probe** is +0.003 to +0.007 with intervals that include 0. The log-probability adds
  nothing the hidden state does not already carry.
- **Answer length** alone scores 0.46–0.62, so length is not the shortcut.
- **In practice:** when the 30% of Turkish answers the probe rates riskiest are dropped, accuracy of
  the rest rises from 0.653 to 0.881 (3B fp16) and from 0.530 to 0.736 (3B 4-bit). Dropping by
  log-probability gives 0.783 and 0.610. The gain is small for 1.5B 4-bit, where only 29% of answers
  are right to begin with (0.286 → 0.398 vs 0.372).

**How many Turkish labels are needed.** Probes trained on n labelled Turkish answers, tested on
Turkish answers about other countries (10 random draws each):

![Learning curve, 1.5B](figures/Qwen2.5-1.5B-Instruct_grouped_learning_curve.png)
![Learning curve, 3B](figures/Qwen2.5-3B-Instruct_grouped_learning_curve.png)

With 50 labels the probe reaches 0.83–0.87 against 0.71–0.80 for the log-probability on the same
test answers, in all four settings. With 25 labels it is clearly ahead in three; for 3B 4-bit the gap
(0.761 vs 0.748) is within the spread of the draws. Adding all English data helps mainly at 25 labels
(most for 3B 4-bit: 0.761 → 0.815) and changes little from 100 labels on.
At 200 labels few test answers remain after removing the training countries, so those points are noisier.

**Calibration.** The English-trained probe ranks Turkish answers well but is overconfident on them:
its mean predicted probability of a correct answer is 0.12–0.21 above the real Turkish accuracy
(ECE 0.18–0.25, against 0.05–0.08 for a probe trained on Turkish). A few Turkish labels to
recalibrate would be needed before using its probabilities.

**Regularization.** The Turkish probe barely changes with C (at most 0.02 apart for C = 0.005–0.5).
English-to-Turkish transfer is better with stronger regularization (C = 0.005: +0.01 to +0.06).
The main tables keep C = 0.05, fixed before any results; choosing C by its Turkish score would tune on the test set.

Results: `results/*_grouped_analysis.csv`.

### Last prompt token (before the answer)
| Model | Precision | Layer | TR baseline | TR-CV | EN→TR |
|---|---|---|---|---|---|
| 1.5B | fp16 | 25 | 0.708 | 0.695 [0.65–0.74] | 0.545 [0.49–0.60] |
| 1.5B | 4-bit | 7 | 0.773 | 0.680 [0.63–0.73] | 0.544 [0.48–0.60] |
| 3B | fp16 | 35 | 0.797 | 0.735 [0.69–0.78] | 0.654 [0.61–0.70] |
| 3B | 4-bit | 7 | 0.747 | 0.606 [0.55–0.65] | 0.509 [0.48–0.54] |

Before answering, the model's state carries some information about whether it will be right, but
less than its own confidence after answering, and that information mostly does not transfer from
English. Plots: [1.5B](figures/Qwen2.5-1.5B-Instruct_probe_q.png), [3B](figures/Qwen2.5-3B-Instruct_probe_q.png).

### What did not hold up
- I expected 4-bit quantization to damage the model's surface confidence (log-prob) more in Turkish
  than the hidden-state signal. The data do not support this: for 3B the baseline drops
  (0.797 → 0.747) but the intervals overlap, and for 1.5B it goes the other way (0.708 → 0.773).
- An earlier version of this analysis used plain AUROC and looked much stronger in English. Most of
  that came from the question-type confound described above.

---

## Limitations
- **One domain, one model family.** Geography facts only, Qwen2.5 only. The result may not hold for
  other kinds of questions or other models.
- **English layer selection rests on one question type.** The models get almost all English
  continent and capital questions right, so English within-type AUROC uses only the phone type
  (17–126 wrong phone answers depending on the setting; only 17 for 3B fp16). That makes the chosen
  layer noisy, especially for 3B.
- **Small n.** 553 questions per language. Intervals are around ±0.03–0.05.
- **Control uses one permutation per run.** It is close to 0.5 at the reported layers and in the
  0.42–0.58 range across layers. `probe.py --n-shuffle 20` repeats it over 20 permutations; those
  numbers are not in the tables above.
- **Automatic labels.** They were checked by hand and fixed, but string matching can still miss
  unusual phrasings. All labels are published.
- **Probe accuracy is not a product.** A within-type AUROC of 0.9 on this set does not mean a
  deployable hallucination detector.

## Related work
- Kadavath et al., 2022. [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221)
- Azaria & Mitchell, 2023. [The Internal State of an LLM Knows When It's Lying](https://arxiv.org/abs/2304.13734)
- Marks & Tegmark, 2023. [The Geometry of Truth](https://arxiv.org/abs/2310.06824)
- Proskurina et al., 2024. [When Quantization Affects Confidence of Large Language Models?](https://aclanthology.org/2024.findings-naacl.124) (Findings of NAACL)

- Alvi et al., 2026. [MultiHaluDet: Multilingual Hallucination Detection via LLM Hidden State Probing](https://aclanthology.org/2026.mellm-1.6/) (MeLLM workshop). Cross-lingual hidden-state probing for French, Bangla and Amharic.
- [arXiv:2601.16766](https://arxiv.org/abs/2601.16766), 2026. Whether hallucination detectors suffer from a low-resource effect; tests detectors in English, German, Hindi, Bengali and Urdu, with 7B–70B models.

Turkish hallucination benchmarks and detectors exist (e.g. HalluVerse25, Turk-LettuceDetect), but they
work on the generated text, not on the model's hidden states, and they do not test transfer from English.

---

## Reproduce

Tested on Windows 11, RTX 4060 Laptop GPU (8 GB), Python 3.12.5, torch 2.16.0+cu135,
transformers 5.27.1, bitsandbytes 0.51.0, scikit-learn 1.10.0. Everything is free and runs locally.
The four runs of one model took under an hour. Disk: ~10 GB for both models, ~1 GB for hidden states.

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
# Install PyTorch with CUDA: take the command from https://pytorch.org/get-started/locally/
pip install -r requirements.txt

# 1. Model answers + hidden states (repeat with --model Qwen/Qwen2.5-3B-Instruct)
foreach ($q in "fp16","4bit") { foreach ($l in "en","tr") {
  python collect.py --data data/questions.jsonl.gz --model Qwen/Qwen2.5-1.5B-Instruct --quant $q --lang $l
} }

# 2. Re-check labels with the final rules (safe to repeat)
python relabel.py --run-dir runs

# 3. Probes, summary table and plots
python probe.py --run-dir runs --model Qwen2.5-1.5B-Instruct --quants fp16 4bit
python probe.py --run-dir runs --model Qwen2.5-3B-Instruct --quants fp16 4bit

# 4. Optional: the same with all questions about a country kept in one fold
python probe.py --run-dir runs --model Qwen2.5-3B-Instruct --group-by-country

# 5. Extra checks: combined probe, length, AUPRC, coverage, label curve, C, calibration
python analyze.py --run-dir runs --model Qwen2.5-3B-Instruct --group-by-country

# Tests for the labelling rules
pip install pytest
python -m pytest tests
```

The hidden-state files (`runs/*.npz`) are not in the repo because they are large; step 1 recreates
them. To rebuild the question set from source:
`python build_dataset.py countries.json data/questions.jsonl.gz`
(`countries.json` from mledoze/countries).

## Repository layout
```
collect.py         run the model, label answers, save hidden states
relabel.py         re-apply the labelling rules to saved runs
probe.py           train probes, print the summary, draw plots
analyze.py         extra checks on saved runs (combined probe, label curve, calibration, ...)
tests/             tests for the labelling rules
build_dataset.py   build the question set from mledoze/countries
data/              questions.jsonl.gz (ODbL)
results/           per-layer results (*.csv) and every model answer (generations/*.jsonl)
figures/           plots shown above
```

## License
- **Code:** MIT, see [LICENSE](LICENSE).
- **Data** (`data/` and `results/generations/`): derived from mledoze/countries and released under
  the [Open Database License (ODbL-1.0)](https://opendatacommons.org/licenses/odbl/1-0/),
  see [data/LICENSE](data/LICENSE).
- **Models** are not redistributed. Qwen2.5-1.5B-Instruct is Apache-2.0. Qwen2.5-3B-Instruct is under the
  [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE)
  (non-commercial). The generations in `results/` were produced for research.

Author: Ruwbom ([@Fisheye-placebo](https://github.com/Fisheye-placebo))
