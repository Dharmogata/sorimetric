"""Transcribe the Zeroth-Korean test set with Whisper and write TSV files
for `sorimetric sweep`.

This needs a machine with internet access to Hugging Face and ideally a
GPU; it was not run in this repository's CI. Typical use:

    pip install "transformers>=4.40" datasets soundfile librosa torch accelerate
    python examples/whisper_zeroth/run.py --model openai/whisper-small --beams 1 5 --limit 500
    sorimetric sweep out/ref.tsv out/whisper-small_beam1.tsv out/whisper-small_beam5.tsv
    sorimetric errors out/ref.tsv out/whisper-small_beam5.tsv

Dataset: kresnik/zeroth_korean on the Hugging Face Hub (Zeroth-Korean,
CC BY 4.0). Change --dataset/--split/--text-field for another corpus.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--dataset", default="kresnik/zeroth_korean")
    ap.add_argument("--split", default="test")
    ap.add_argument("--text-field", default=None, help="auto-detected if omitted")
    ap.add_argument("--beams", type=int, nargs="+", default=[1, 5])
    ap.add_argument("--limit", type=int, default=None, help="first N utterances only")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", type=Path, default=Path("out"))
    args = ap.parse_args()

    import torch
    from datasets import Audio, load_dataset
    from transformers import pipeline

    ds = load_dataset(args.dataset, split=args.split)
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    ds = ds.cast_column("audio", Audio(sampling_rate=16000))
    field = args.text_field or next(f for f in ("text", "sentence", "transcription") if f in ds.column_names)

    args.out.mkdir(parents=True, exist_ok=True)
    ids = [f"zeroth_{i:05d}" for i in range(len(ds))]
    with open(args.out / "ref.tsv", "w", encoding="utf-8") as f:
        for uid, text in zip(ids, ds[field]):
            f.write(f"{uid}\t{text}\n")

    device = 0 if torch.cuda.is_available() else -1
    dtype = torch.float16 if device == 0 else torch.float32
    asr = pipeline("automatic-speech-recognition", model=args.model, device=device, torch_dtype=dtype)
    name = args.model.split("/")[-1]
    audio = [{"raw": a["array"], "sampling_rate": a["sampling_rate"]} for a in ds["audio"]]
    for beams in args.beams:
        outs = asr(
            audio,
            batch_size=args.batch_size,
            generate_kwargs={"language": "korean", "task": "transcribe", "num_beams": beams},
        )
        path = args.out / f"{name}_beam{beams}.tsv"
        with open(path, "w", encoding="utf-8") as f:
            for uid, o in zip(ids, outs):
                f.write(f"{uid}\t{o['text'].strip()}\n")
        print("wrote", path)


if __name__ == "__main__":
    main()
