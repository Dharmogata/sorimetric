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

`examples/whisper_zeroth/run.py` transcribes the Zeroth-Korean test set (CC BY 4.0) with any Whisper checkpoint and one or more beam sizes. It writes TSVs for `sorimetric sweep` and `sorimetric errors`. It needs Hugging Face access and preferably a GPU, so it is **not run in CI and its results are not reported here**.

```bash
pip install "transformers>=4.40" datasets soundfile librosa torch accelerate
python examples/whisper_zeroth/run.py --model openai/whisper-small --beams 1 5 --limit 500
sorimetric sweep  out/ref.tsv out/whisper-small_beam1.tsv out/whisper-small_beam5.tsv
sorimetric errors out/ref.tsv out/whisper-small_beam5.tsv
```

## Known limitations

* Numbers are spelled in Sino-Korean only. Native-Korean counting (`세 시`, `다섯 개`) depends on the counter word and is not handled, so `3시` vs `세 시` still counts as an error.
* The particle category uses a fixed list of common particles. It needs no morphological analyser, but it misses verb-ending slips.
* The char n-gram LM is a reference implementation for the methods (KN smoothing, pruning, EM mixing). Production systems would use KenLM or a neural LM on subwords.
* The `simulate` error model exists to test this library. It is not a model of any recogniser.

## License

MIT for the code. The corpora keep their own licences (NSMC: CC0; korean-english-park: CC BY-SA 3.0; Zeroth-Korean: CC BY 4.0).
