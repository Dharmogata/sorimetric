#!/bin/bash
# After fine-tuning: decode dev for LM tuning, rescore, then 8-bit comparison.
set -e
cd /mnt/c/Users/gwans/sorimetric-src/sorimetric/experiments/whisper_zeroth
PY=~/asr-venv/bin/python
W=~/asr-data/work; D=~/asr-data/zeroth; C=~/asr-data/ckpt/whisper-small-zeroth
until grep -q FT_DONE ~/asr-data/run_finetune.log 2>/dev/null; do sleep 30; done
[ -s results/ft-small_beam5_dev.nbest.jsonl ] || $PY -u transcribe.py $W $D results --model $C --tag ft-small --split dev --beams 5 --batch 4 2>&1 | grep -E '^\{|Error'
$PY -u rescore.py $W ~/asr-data/text/news/korean-english-park.train.ko results --tag ft-small 2>&1 | tee results/rescore.log
$PY -u transcribe.py $W $D results --model $C --tag ft-small_int8 --int8 --beams 1 --batch 16 2>&1 | grep -E '^\{|Error'
$PY -u transcribe.py $W $D results --beams 5 --batch 4 2>&1 | grep -E '^{|Error'   # re-run baseline beams with the fixed n-best decoder
$PY -u transcribe.py $W $D results --tag whisper-small_int8 --int8 --beams 1 --batch 16 2>&1 | grep -E '^\{|Error'
~/asr-venv/bin/sorimetric sweep results/test_ref.tsv results/whisper-small_beam1.tsv results/whisper-small_beam5.tsv \
  results/whisper-small_int8_beam1.tsv results/ft-small_beam1.tsv results/ft-small_beam5.tsv \
  results/ft-small_beam5_lm.tsv results/ft-small_int8_beam1.tsv | tee results/sweep.txt
echo POST_DONE
