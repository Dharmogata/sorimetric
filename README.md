# sorimetric

Korean-aware evaluation, error analysis and LM/training-data tools for speech recognition (ASR).

A single CER number tells you that a Korean ASR system got worse. It does not tell you why, whether the change is real, or which training text would fix it. `sorimetric` covers that loop:

| Step | What it does | Module |
|---|---|---|
| Normalise | Applies the same text normalisation to reference and hypothesis: NFC, full-width folding, punctuation, and Sino-Korean number spelling (`25.5%` → `이십오점오퍼센트`). Compatibility jamo (`ㅋㅋ`) are left untouched. | `normalize` |
| Score | Reports CER (syllables), JER (jamo), WER (eojeol) and SER, all from one alignment. | `metrics`, `align` |
| Decide | Gives bootstrap confidence intervals and a paired bootstrap test, so you can tell whether a new beam size, LM weight or checkpoint is really better. | `stats` |
| Diagnose | Sorts errors into Korean categories (spacing, number format, particle, single-jamo, deletion, insertion) and counts syllable and jamo confusion pairs. | `errors`, `jamo` |
| Fix the data | Removes exact and near duplicates (MinHash/LSH), clusters text (char TF-IDF + k-means), and selects in-domain data with Moore-Lewis. | `data` |
| Fix the LM | Provides an interpolated Kneser-Ney char n-gram LM, count pruning, and EM interpolation weights across domain LMs. | `lm` |

Pure Python + NumPy + scikit-learn. 52 tests, CI on Python 3.10 and 3.12.

```bash
pip install -e ".[test]"
sorimetric score  ref.tsv hyp.tsv                  # CER/JER/WER/SER + 95% CI
sorimetric compare ref.tsv beam1.tsv beam5.tsv     # paired bootstrap, p-value
sorimetric sweep  ref.tsv base.tsv lmw0.3.tsv lmw0.5.tsv   # tuning table vs baseline
sorimetric errors ref.tsv hyp.tsv                  # categories + confusion pairs
sorimetric lm-mix --train news.txt chat.txt --dev chat_dev.txt
sorimetric lm-prune --train chat.txt --dev chat_dev.txt
sorimetric dedupe corpus.txt corpus.dedup.txt
sorimetric cluster corpus.txt -k 8
sorimetric select --pool web.txt --in-domain seed.txt --top 50000 selected.txt
```

Transcripts are `id<TAB>text` or Kaldi-style `id text`. A reference with no hypothesis is an error unless you pass `--allow-missing`, which scores it as empty. Silently dropping utterances makes a system look better than it is.

```text
$ sorimetric errors examples/tiny/ref.tsv examples/tiny/hyp.tsv --top 3
error regions: 4
  spacing             1   25.0%
                            '학교에 간다' -> '학교에간다'
  number_format       1   25.0%
                               '3시에' -> '삼시에'
  particle            1   25.0%
                               '학교에' -> '학교에서'
  single_jamo         1   25.0%
                                '되요' -> '돼요'
  ...
top jamo confusions (slot: ref -> hyp):
  medial  ㅚ -> ㅙ  1
```

## Results

All numbers below come from `experiments/` and can be reproduced with `scripts/fetch_data.sh data && python experiments/text_experiments.py data && python experiments/asr_scoring_demo.py data`. The whole run takes about a minute on a 2-core CPU.

The data is public Korean text: NSMC movie reviews (CC0), standing in for a conversational target domain, and Korean news from `korean-english-park` (CC BY-SA 3.0), standing in for a large out-of-domain pool. The data is not redistributed in this repo.

### 1. Why Korean ASR is scored by CER, and why the scorer must be Korean-aware

The sentences below are real (2,000 reviews and news sentences), but the **hypotheses are synthetic**. Errors were injected at known rates (`sorimetric.simulate`) to test the scorer against ground truth. They say nothing about any real recogniser; for that, see [Evaluating a real model](#evaluating-a-real-model).

| System | CER (95% CI) | JER | WER | CER, digits not normalised |
|---|---|---|---|---|
| spacing_heavy (spacing + number format only) | 0.19% (0.12–0.26) | 0.19% | **28.00%** | 1.26% |
| acoustic (vowel / batchim / particle slips) | 4.31% (4.05–4.59) | 3.27% | 10.59% | 4.31% |
| acoustic_tuned (30% fewer acoustic errors) | 3.11% (2.85–3.38) | 2.34% | 8.14% | 3.11% |

* By WER, the spacing-heavy system looks **2.6× worse** than the acoustic one. Yet its words are almost all right: 85% of its error regions are spacing, which Korean writers themselves do not agree on.
* Without number normalisation, `3시` vs `삼시` alone raises that system's CER 6.6× (0.19% → 1.26%).
* The error analysis recovers the injected error types: 51% single-jamo, 10% particle and 21% deletion for `acoustic`. Its top jamo confusions are dropped batchim (ㄴ, ㄹ, ㅇ) and ㅐ↔ㅔ, exactly what was injected.
* Paired bootstrap, `acoustic` vs `acoustic_tuned`: −1.20 CER points (95% CI −1.59 to −0.82, p < 0.001). The tuned system is better on 710 utterances and worse on 448. That is why a per-utterance test beats eyeballing two corpus numbers.

### 2. Training-data curation on real text

| Experiment | Result |
|---|---|
| De-duplication, 174,844 cleaned reviews | 1,292 exact + 309 near duplicates removed (e.g. `추억의 영화 ㅋㅋ` / `추억의 영화 ㅋ`) |
| Clustering a 50/50 review + news mix (20,000 lines), k=2 | 96.5% purity against the true source, no labels used |
| Same, k=8 | 92% purity; clusters split by register, e.g. `진짜 재밌 어요 ㅋㅋ` vs `했다 에서 말했` |
| Moore-Lewis selection: pick 3,500 lines from a 35,000-line pool (10% reviews), using a 1,000-line review seed | Selection is 89.6% reviews (random: 10.3%); LM perplexity on held-out reviews is **27.1 vs 57.5** for random |

### 3. Language-model interpolation and pruning (char 5-gram, interpolated Kneser-Ney)

Here the target is reviews, with only 2,000 in-domain sentences and 30,000 news sentences. Test set: 1,000 held-out reviews.

| LM | Test perplexity |
|---|---|
| in-domain only (2k) | 31.63 |
| out-of-domain only (30k) | 87.94 |
| linear mix, equal weights | 28.98 |
| linear mix, **EM weights** (0.78 / 0.22, tuned on a separate dev set) | **27.28** |

Count pruning of a 40k-sentence review LM:

| min count | n-gram entries | test ppl |
|---|---|---|
| 1 (unpruned) | 1,656,597 | 17.44 |
| 2 | 314,480 | 18.15 |
| 3 | 155,930 | 19.86 |
| 5 | 73,347 | 22.74 |
| 10 | 29,088 | 29.01 |

Pruning singletons removes 81% of the model for +4% perplexity. The curve gets steep after that.

## Evaluating a real model

`experiments/whisper_zeroth/` fine-tunes Whisper-small on Zeroth-Korean (CC BY 4.0), rescores its beams with the `lm` module, and compares 8-bit weights. All of it is scored with this library. The hypotheses, n-best lists, logs and decode timings are in `experiments/whisper_zeroth/results/`. It needs a GPU and is not run in CI. These numbers come from one RTX 3080 Ti Laptop GPU and one training seed.

### A text leak in the standard split

Zeroth's test speakers are not in train, but its sentences are. The corpus has about 3,000 sentences, each read by several speakers, and **456 of the 457 test sentences are also read in the training set**. Fine-tuning on the raw train split, or training an LM on its transcripts, would let a model memorise the test text. `prepare.py` makes speaker- *and* text-disjoint splits:

| Split | Utterances | Sentences | Speakers |
|---|---|---|---|
| train (3,030 test-sentence readings and all dev-sentence readings removed) | 13,128 | 1,859 | 99 |
| dev (for early checks and LM tuning) | 805 | 722 | 6 |
| test (unchanged) | 457 | 457 | 10 |

### Results on the test set

| System | CER (95% CI) | JER | WER |
|---|---|---|---|
| whisper-small, greedy | 7.86% (7.07–8.72) | 4.65% | 33.29% |
| whisper-small, beam 5 | 6.96% (6.14–7.82) | 4.09% | 31.95% |
| whisper-small, 8-bit weights, greedy | 8.33% (7.09–9.94) | 4.97% | 34.11% |
| fine-tuned, greedy | 7.54% (5.90–9.89) | 4.70% | 24.82% |
| fine-tuned, beam 5 | 6.53% (5.33–8.65) | 3.68% | 23.25% |
| **fine-tuned, beam 5 + LM rescoring** | **6.32% (5.15–8.40)** | **3.57%** | **22.54%** |
| fine-tuned, 8-bit weights, greedy | 7.42% (5.84–9.86) | 4.48% | 24.20% |

![CER with 95% bootstrap intervals for each system](experiments/whisper_zeroth/figures/cer_by_system.png)

What the paired bootstrap tests (`sorimetric compare`) say:

* **Beam search helps:** beam 5 vs greedy, −0.91 CER points, p < 0.001.
* **Fine-tuning mostly changes the style.** WER falls by 8.7 points, mostly because the model learns to spell out numbers as the transcripts do (number-format error regions 74 → 0). Spacing and single-jamo regions do not fall (174 → 205 and 185 → 208). The CER gain (6.96% → 6.53%) is not significant (p = 0.49; 167 utterances better, 121 worse). One cause is a single repetition loop: the fine-tuned model repeats one phrase five times on one utterance (161 character errors on a 63-character reference). Leaving out each system's three worst utterances gives 6.40% → 5.52%. Fine-tuning also removed a hallucination the base model produced on another utterance. Dev loss was lowest at 500 of 1,500 steps (0.245 vs 0.256 at the end). With only 1,859 distinct training sentences, the model starts to memorise text.
* **LM rescoring helps.** The LM is a char 5-gram from the `lm` module: one model on the 1,859 training sentences and one on 40k news sentences (korean-english-park, none of which match a dev or test sentence). Each beam is scored as `AM + λ·LM`, with the LM log-probability averaged per character. EM on dev text set the mixture weights to 0.49 / 0.51; Zeroth's prompts are news sentences, so the news LM is as useful as the in-domain one. λ = 0.25 was picked on dev (dev CER 5.62% → 5.37%), and test was scored once. Result: −0.21 CER points, 95% CI −0.38 to −0.03, p = 0.026, 70 utterances better and 34 worse. The 5-best oracle is 4.98%, so most of the available gain is still left.
* **8-bit weights (bitsandbytes LLM.int8) cut weight memory from 461 MB to 272 MB** with no significant CER change: p = 0.35 for the base model, p = 0.54 for the fine-tuned one. Greedy decoding was 2.4–3.8× *slower*, though (RTF 0.011–0.018 → 0.041). This kind of quantisation saves memory, not time; for speed, use an inference engine with int8 kernels.

![LM weight vs dev CER](experiments/whisper_zeroth/figures/lm_weight.png)

![Error regions by Korean category, base vs fine-tuned](experiments/whisper_zeroth/figures/error_categories.png)

Error analysis of the base model (`sorimetric errors`) puts 20% of error regions in single-jamo confusions. The top confusions are ㅎ→ㅇ (intervocalic /h/ weakening), ㅐ→ㅔ (a merged vowel pair in modern Seoul speech) and 에↔의 (the particle 의 is usually pronounced [에]). These errors are acoustically ambiguous, so they are what an LM can fix.

![Training and dev loss](experiments/whisper_zeroth/figures/training_curve.png)

Training: full fine-tuning, AdamW (lr 1e-5, 200 warm-up steps, then linear decay), effective batch 16, bf16 autocast, 1,500 steps (1.8 epochs). It took 62 minutes on the laptop GPU.

```bash
pip install soundfile librosa torch transformers accelerate bitsandbytes pyarrow
cd experiments/whisper_zeroth
python prepare.py DATA_DIR WORK_DIR                 # parquet files from kresnik/zeroth_korean
python transcribe.py WORK_DIR DATA_DIR results --beams 1 5
python finetune.py WORK_DIR DATA_DIR CKPT_DIR
python transcribe.py WORK_DIR DATA_DIR results --model CKPT_DIR --tag ft-small --beams 1 5
python transcribe.py WORK_DIR DATA_DIR results --model CKPT_DIR --tag ft-small --split dev --beams 5
python rescore.py WORK_DIR NEWS_TXT results --tag ft-small
python make_figures.py                              # needs matplotlib
```

`run_finetune.sh` and `run_post.sh` run these steps in order. One implementation note: in `transformers` 4.57, `WhisperForConditionalGeneration.generate(num_return_sequences=k)` returned the 1-best k times. For a real n-best, `transcribe.py` calls the generic beam search with the Korean transcription prompt forced.

Not done yet:
* shallow fusion, where the LM scores each step inside the beam search;
* temperature fallback for repetition loops (all five beams of the looping utterance repeat, so a compression-ratio filter over the n-best cannot fix it);
* early stopping;
* multiple training seeds.

The older single-script example in `examples/whisper_zeroth/run.py` still works for scoring any checkpoint.

## Known limitations

* Numbers are spelled in Sino-Korean only. Native-Korean counting (`세 시`, `다섯 개`) depends on the counter word and is not handled, so `3시` vs `세 시` still counts as an error.
* The particle category uses a fixed list of common particles. It needs no morphological analyser, but it misses verb-ending slips.
* The char n-gram LM is a reference implementation for the methods (KN smoothing, pruning, EM mixing). Production systems would use KenLM or a neural LM on subwords.
* The `simulate` error model exists to test this library. It is not a model of any recogniser.

## License

MIT for the code. The corpora keep their own licences (NSMC: CC0; korean-english-park: CC BY-SA 3.0; Zeroth-Korean: CC BY 4.0). The Zeroth-Korean transcripts and model outputs in `experiments/whisper_zeroth/results/` are shared under the same CC BY 4.0 licence, with attribution to the Zeroth project.
