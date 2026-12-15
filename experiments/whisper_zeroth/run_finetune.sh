#!/bin/bash
# Fine-tune whisper-small on the leak-free Zeroth split, then decode test and dev.
set -e
cd /mnt/c/Users/gwans/sorimetric-src/sorimetric/experiments/whisper_zeroth
PY=~/asr-venv/bin/python
W=~/asr-data/work; D=~/asr-data/zeroth; C=~/asr-data/ckpt/whisper-small-zeroth
[ -f $C/model.safetensors ] || $PY -u finetune.py $W $D $C 2>&1 | grep --line-buffered -v -i warn | tee results/finetune.log
cp $C/train_log.json results/finetune_train_log.json
$PY -u transcribe.py $W $D results --model $C --tag ft-small --beams 1 --batch 16 2>&1 | grep -E '^\{|Error'
$PY -u transcribe.py $W $D results --model $C --tag ft-small --beams 5 --batch 4 2>&1 | grep -E '^\{|Error'
echo FT_DONE
