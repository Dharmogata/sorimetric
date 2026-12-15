"""Full fine-tuning of Whisper on the leak-free Zeroth-Korean train split.

Plain PyTorch loop (no Trainer) so every choice is visible:
AdamW, linear warm-up then linear decay, bf16 autocast, gradient
accumulation, dev loss on held-out speakers/sentences every --eval_every
steps. Audio is kept as compressed FLAC bytes in memory and decoded to
log-mel features in DataLoader workers.

Usage:
    python finetune.py WORK_DIR DATA_DIR CKPT_DIR [--steps 1500] [--lr 1e-5]
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def load_bytes(data: Path, rows: list) -> list[bytes]:
    by_file: dict[str, list[int]] = {}
    for f, r, *_ in rows:
        by_file.setdefault(f, []).append(r)
    cache = {}
    for f, idx in by_file.items():
        col = pq.read_table(data / f, columns=["audio"]).take(idx).column("audio").to_pylist()
        for r, a in zip(idx, col):
            cache[(f, r)] = a["bytes"]
    return [cache[(f, r)] for f, r, *_ in rows]


class ZerothSet(Dataset):
    def __init__(self, blobs, texts, proc):
        self.blobs, self.texts, self.proc = blobs, texts, proc

    def __len__(self):
        return len(self.blobs)

    def __getitem__(self, i):
        x, sr = sf.read(io.BytesIO(self.blobs[i]), dtype="float32")
        feats = self.proc.feature_extractor(x, sampling_rate=sr).input_features[0]
        labels = self.proc.tokenizer(self.texts[i]).input_ids
        return feats, labels


def collate(batch, sot_id, pad=-100):
    feats = torch.tensor(np.stack([b[0] for b in batch]))
    labs = [b[1][1:] if b[1][0] == sot_id else b[1] for b in batch]  # model prepends SOT itself
    n = max(map(len, labs))
    labels = torch.full((len(labs), n), pad, dtype=torch.long)
    for i, l in enumerate(labs):
        labels[i, : len(l)] = torch.tensor(l)
    return feats, labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=16, help="effective batch")
    ap.add_argument("--accum", type=int, default=2, help="micro-batches per step")
    ap.add_argument("--ckpt_grad", action="store_true", help="gradient checkpointing")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--dev_n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    man = json.loads((args.work / "manifest.json").read_text(encoding="utf-8"))
    dev_rows = random.Random(1).sample(man["dev"], args.dev_n)
    proc = WhisperProcessor.from_pretrained(args.model)
    proc.tokenizer.set_prefix_tokens(language="korean", task="transcribe")
    sot = proc.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")

    t0 = time.time()
    train_ds = ZerothSet(load_bytes(args.data, man["train"]), [r[3] for r in man["train"]], proc)
    dev_ds = ZerothSet(load_bytes(args.data, dev_rows), [r[3] for r in dev_rows], proc)
    print(f"loaded {len(train_ds)} train / {len(dev_ds)} dev in {time.time() - t0:.0f}s", flush=True)

    col = lambda b: collate(b, sot)
    g = torch.Generator().manual_seed(args.seed)
    micro = args.batch // args.accum
    train_dl = DataLoader(train_ds, micro, shuffle=True, num_workers=4, collate_fn=col,
                          drop_last=True, generator=g, persistent_workers=True)
    dev_dl = DataLoader(dev_ds, micro, num_workers=2, collate_fn=col)

    model = WhisperForConditionalGeneration.from_pretrained(args.model).cuda()
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    if args.ckpt_grad:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / args.warmup, max(0.0, (args.steps - s) / (args.steps - args.warmup)))
    )

    def dev_loss() -> float:
        model.eval()
        tot = n = 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for feats, labels in dev_dl:
                out = model(input_features=feats.cuda(), labels=labels.cuda())
                k = (labels != -100).sum().item()
                tot += out.loss.item() * k
                n += k
        model.train()
        return tot / n

    log = []
    d0 = dev_loss()
    print(f"step 0 dev_loss {d0:.4f}", flush=True)
    log.append({"step": 0, "dev_loss": d0})
    model.train()
    step, run, t0 = 0, 0.0, time.time()
    while step < args.steps:
        it = iter(train_dl)
        while True:
            try:
                micro_batches = [next(it) for _ in range(args.accum)]
            except StopIteration:
                break
            # weight each micro-batch by its token count so the step equals one big batch
            ntok = sum((lab != -100).sum().item() for _, lab in micro_batches)
            loss_val = 0.0
            for feats, labels in micro_batches:
                k = (labels != -100).sum().item()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(input_features=feats.cuda(), labels=labels.cuda()).loss * (k / ntok)
                loss.backward()
                loss_val += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            run += loss_val
            if step % args.log_every == 0:
                el = time.time() - t0
                print(f"step {step}/{args.steps} loss {run / args.log_every:.4f} lr {sched.get_last_lr()[0]:.2e} "
                      f"{el / step:.2f}s/step eta {el / step * (args.steps - step) / 60:.0f}min", flush=True)
                log.append({"step": step, "train_loss": run / args.log_every})
                run = 0.0
            if step % args.eval_every == 0 or step == args.steps:
                d = dev_loss()
                print(f"step {step} dev_loss {d:.4f}", flush=True)
                log.append({"step": step, "dev_loss": d})
            if step >= args.steps:
                break

    args.ckpt.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = True
    model.save_pretrained(args.ckpt)
    proc.save_pretrained(args.ckpt)
    info = {"args": {k: str(v) for k, v in vars(args).items()}, "log": log,
            "train_utts": len(train_ds), "minutes": round((time.time() - t0) / 60, 1),
            "epochs": round(args.steps * args.batch / len(train_ds), 2)}
    (args.ckpt / "train_log.json").write_text(json.dumps(info, indent=2))
    print("saved", args.ckpt, flush=True)


if __name__ == "__main__":
    main()
