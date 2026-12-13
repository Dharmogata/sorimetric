#!/usr/bin/env bash
# Fetch the public corpora used in experiments/ (not redistributed here).
#   NSMC movie reviews            CC0               github.com/e9t/nsmc
#   Korean news (korean-english-park) CC BY-SA 3.0  github.com/jungyeul/korean-parallel-corpora
set -euo pipefail
DATA=${1:-data}
mkdir -p "$DATA/news"
[ -d "$DATA/nsmc" ] || git clone --depth 1 https://github.com/e9t/nsmc "$DATA/nsmc"
[ -d "$DATA/kpc" ] || git clone --depth 1 https://github.com/jungyeul/korean-parallel-corpora "$DATA/kpc"
tar -xzf "$DATA/kpc/korean-english-news-v1/korean-english-park.train.tar.gz" -C "$DATA/news" korean-english-park.train.ko
echo "data ready in $DATA"
