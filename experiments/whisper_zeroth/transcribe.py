"""Transcribe a Zeroth-Korean split with a Whisper checkpoint.

Writes, for each beam size:
    <out>/<tag>_beam<k>.tsv        1-best hypotheses (id<TAB>text)
    <out>/<tag>_beam<k>.nbest.jsonl  all beams with model log-scores (k > 1)
    <out>/<tag>_beam<k>.meta.json  decode time, peak GPU memory, settings

Usage:
    python transcribe.py WORK_DIR DATA_DIR OUT_DIR --model openai/whisper-small \
        --split test --beams 1 5 [--int8] [--tag name]
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from transformers import GenerationMixin, WhisperForConditionalGeneration, WhisperProcessor


def load_audio(data: Path, rows: list) -> list[np.ndarray]:
    by_file: dict[str, list[int]] = {}
    for f, r, *_ in rows:
        by_file.setdefault(f, []).append(r)
    cache = {}
    for f, idx in by_file.items():
        t = pq.read_table(data / f, columns=["audio"]).take(idx).column("audio").to_pylist()
        for r, a in zip(idx, t):
            x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
            assert sr == 16000, sr
            cache[(f, r)] = x
    return [cache[(f, r)] for f, r, *_ in rows]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--processor", default=None, help="defaults to --model")
    ap.add_argument("--split", default="test")
    ap.add_argument("--beams", type=int, nargs="+", default=[1, 5])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--int8", action="store_true", help="load weights in 8-bit (bitsandbytes)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    rows = json.loads((args.work / "manifest.json").read_text(encoding="utf-8"))[args.split]
    if args.limit:
        rows = rows[: args.limit]
    audio = load_audio(args.data, rows)
    order = np.argsort([-len(a) for a in audio])  # long first: similar lengths per batch

    proc = WhisperProcessor.from_pretrained(args.processor or args.model)
    if args.int8:
        from transformers import BitsAndBytesConfig

        model = WhisperForConditionalGeneration.from_pretrained(
            args.model, quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map={"": 0}
        )
        dtype = torch.float16
    else:
        model = WhisperForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.float16).cuda()
        dtype = torch.float16
    model.eval()
    weight_mb = model.get_memory_footprint() / 2**20
    prompt = proc.tokenizer.convert_tokens_to_ids(
        ["<|startoftranscript|>", "<|ko|>", "<|transcribe|>", "<|notimestamps|>"]
    )
    gen_cfg = copy.deepcopy(model.generation_config)
    gen_cfg.forced_decoder_ids = None
    gen_cfg.begin_suppress_tokens = None
    tag = args.tag or args.model.rstrip("/").split("/")[-1] + ("_int8" if args.int8 else "")
    args.out.mkdir(parents=True, exist_ok=True)

    for k in args.beams:
        hyps: dict[int, str] = {}
        nbest: dict[int, list] = {}
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        for s in range(0, len(order), args.batch):
            idx = order[s : s + args.batch]
            feats = proc.feature_extractor(
                [audio[i] for i in idx], sampling_rate=16000, return_tensors="pt"
            ).input_features.to("cuda", dtype)
            with torch.no_grad():
                if k == 1:
                    g = model.generate(
                        feats, language="korean", task="transcribe",
                        max_new_tokens=200, return_dict_in_generate=True,
                    )
                else:
                    # Whisper's own generate() returns the 1-best k times when
                    # num_return_sequences=k, so call the generic beam search
                    # with the Korean transcription prompt forced as a prefix.
                    dec = torch.tensor([prompt] * len(idx), device="cuda")
                    g = GenerationMixin.generate(
                        model, input_features=feats, decoder_input_ids=dec,
                        generation_config=gen_cfg, num_beams=k, num_return_sequences=k,
                        max_new_tokens=200, return_dict_in_generate=True, output_scores=True,
                    )
            texts = proc.batch_decode(g.sequences, skip_special_tokens=True)
            scores = g.sequences_scores.tolist() if k > 1 else [0.0] * len(texts)
            for j, i in enumerate(idx):
                cand = [(texts[j * k + b].strip(), scores[j * k + b]) for b in range(k)]
                hyps[int(i)] = cand[0][0]
                nbest[int(i)] = cand
        torch.cuda.synchronize()
        secs = time.time() - t0
        base = args.out / f"{tag}_beam{k}{'' if args.split == 'test' else '_' + args.split}"
        with open(f"{base}.tsv", "w", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                f.write(f"{r[2]}\t{hyps[i]}\n")
        if k > 1:
            with open(f"{base}.nbest.jsonl", "w", encoding="utf-8") as f:
                for i, r in enumerate(rows):
                    f.write(json.dumps({"id": r[2], "nbest": nbest[i]}, ensure_ascii=False) + "\n")
        audio_sec = sum(len(a) for a in audio) / 16000
        meta = {
            "model": args.model, "split": args.split, "beams": k, "int8": args.int8,
            "utterances": len(rows), "audio_seconds": round(audio_sec, 1),
            "decode_seconds": round(secs, 1), "rtf": round(secs / audio_sec, 4),
            "weights_mb": round(weight_mb, 1),
            "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "batch": args.batch, "gpu": torch.cuda.get_device_name(0),
        }
        Path(f"{base}.meta.json").write_text(json.dumps(meta, indent=2))
        print(json.dumps(meta))


if __name__ == "__main__":
    main()
