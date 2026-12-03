# data.py - stream raw pretraining text into flat token binaries (no chat format, no masking)
"""Phase 1: raw-text pretraining corpus.

Streams FineWeb-Edu + Cosmopedia v2 + Python-Edu, trains a fresh SentencePiece
tokenizer on the incoming text, and appends token ids to flat .bin files.
Documents are joined with EOS; every position is a training target.

Chat markers and assistant-only masking belong to phase 2 (SFT), not here.
"""
import argparse
import json
import os
import random
import re
import shlex
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
from datasets import load_dataset
from tqdm import tqdm

SPECIAL_TOKENS = {
    "<unk>": 0,
    "<bos>": 1,
    "<eos>": 2,
    "<|user|>": 3,
    "<|assistant|>": 4,
}
N_SPECIAL = len(SPECIAL_TOKENS)
SPECIAL_PATTERN = re.compile(r"(<\|user\|>|<\|assistant\|>)")

# Budgets are in OUR tokenizer's tokens, not the gpt2 counts HF quotes, so the
# final total lands near the target rather than exactly on it.
SOURCES = [
    {"name": "fineweb-edu", "repo": "HuggingFaceFW/fineweb-edu",
     "config": "sample-10BT", "field": "text", "budget": 2_100_000_000},
    {"name": "cosmopedia-v2", "repo": "HuggingFaceTB/smollm-corpus",
     "config": "cosmopedia-v2", "field": "text", "budget": 600_000_000},
    {"name": "python-edu", "repo": "HuggingFaceTB/smollm-corpus",
     "config": "python-edu", "field": "text", "budget": 300_000_000},
]

CHUNK_TOKENS = 4_000_000     # flush every ~4M tokens: 16MB ids buffer, bounded RAM
TOK_SAMPLE_DOCS = 50_000     # documents held back to train the tokenizer on
TOK_SAMPLE_CHARS = 4_000     # per-doc cap keeps the SP corpus near 200MB
MIN_DOC_CHARS = 200          # web scrapings shorter than this are navigation noise
VAL_EVERY = 200              # every 200th document goes to validation
MAX_RETRIES = 8


class Tokenizer:
    """Same interface train.py and generate.py expect; ids 0-4 stay reserved."""

    def __init__(self, model_path):
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(str(model_path))
        self.vocab_size = len(self.sp) + N_SPECIAL

    def encode(self, text):
        ids = []
        for piece in SPECIAL_PATTERN.split(text):
            if not piece:
                continue
            if piece in SPECIAL_TOKENS:
                ids.append(SPECIAL_TOKENS[piece])
            else:
                ids.extend(i + N_SPECIAL for i in self.sp.Encode(piece, out_type=int))
        return ids

    def decode(self, ids):
        return self.sp.Decode([i - N_SPECIAL for i in ids if i >= N_SPECIAL])

    @property
    def eos_token_id(self):
        return SPECIAL_TOKENS["<eos>"]

    @property
    def user_token_id(self):
        return SPECIAL_TOKENS["<|user|>"]

    @property
    def assistant_token_id(self):
        return SPECIAL_TOKENS["<|assistant|>"]


class BinWriter:
    """Append-only int32 writer with bounded buffers and crash-consistent resume."""

    def __init__(self, ids_path, mask_path, start_tokens=0, write_mask=True):
        self.ids_path = Path(ids_path)
        self.mask_path = Path(mask_path) if mask_path else None
        self.write_mask = write_mask and mask_path is not None
        self.n = start_tokens
        # A crash between the two flush writes can leave extra bytes; the state
        # file's token count is the truth, so cut back to it before appending.
        for p in filter(None, (self.ids_path, self.mask_path if self.write_mask else None)):
            if p.exists():
                with open(p, "r+b") as f:
                    f.truncate(start_tokens * 4)
        self.f_ids = open(self.ids_path, "ab")
        self.f_mask = open(self.mask_path, "ab") if self.write_mask else None
        self.buf = []
        self._ones = np.ones(CHUNK_TOKENS + 8192, dtype=np.int32)

    def add(self, ids):
        self.buf.extend(ids)
        if len(self.buf) >= CHUNK_TOKENS:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        arr = np.asarray(self.buf, dtype=np.int32)
        arr.tofile(self.f_ids)
        if self.f_mask is not None:
            # Pretraining trains on every position, so the mask is all ones.
            self._ones[:arr.size].tofile(self.f_mask)
        self.f_ids.flush()
        if self.f_mask is not None:
            self.f_mask.flush()
        self.n += arr.size
        self.buf.clear()

    def close(self):
        self.flush()
        self.f_ids.close()
        if self.f_mask is not None:
            self.f_mask.close()


def open_stream(src, skip):
    ds = load_dataset(src["repo"], name=src["config"], split="train", streaming=True)
    if skip:
        ds = ds.skip(skip)
    return iter(ds)


def train_tokenizer(corpus_path, out_dir, vocab_size):
    prefix = str(Path(out_dir) / "tok")
    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=prefix,
        vocab_size=vocab_size - N_SPECIAL,
        model_type="bpe",
        character_coverage=0.9995,
        byte_fallback=True,          # never emit unk for stray bytes in web text
        input_sentence_size=2_000_000,
        shuffle_input_sentence=True,
        num_threads=os.cpu_count() or 4,
        max_sentencepiece_length=16,
    )
    return prefix + ".model"


def load_state(path):
    if Path(path).exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def save_state(path, state):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="datasets")
    ap.add_argument("--vocab-size", type=int, default=16384)
    ap.add_argument("--tokens", type=float, default=3e9, help="total token budget")
    ap.add_argument("--no-mask", action="store_true",
                   help="skip the all-ones mask files (needs a train.py that defaults to ones)")
    ap.add_argument("--fresh", action="store_true", help="ignore saved progress")
    ap.add_argument("--force", action="store_true", help="allow overwriting existing binaries")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "pretrain_state.json"
    tok_path = out / "tok.model"
    corpus_path = out / "tok_corpus.txt"

    scale = args.tokens / sum(s["budget"] for s in SOURCES)
    sources = [dict(s, budget=int(s["budget"] * scale)) for s in SOURCES]

    state = None if args.fresh else load_state(state_path)
    if state is None:
        if not args.force and (out / "train_ids.bin").exists():
            raise SystemExit(
                f"{out}/train_ids.bin already exists (your old SFT data?). "
                "Back it up, then rerun with --force, or pick a different --out.")
        state = {"vocab_size": args.vocab_size, "tokenizer_ready": False,
                 "write_mask": not args.no_mask,
                 "sources": {s["name"]: {"docs": 0, "train": 0, "val": 0} for s in sources}}
    elif state["vocab_size"] != args.vocab_size:
        raise SystemExit("saved progress used a different --vocab-size; use --fresh to restart")

    print("=" * 72)
    print("RAVENTH PRETRAIN DATA")
    print("=" * 72)
    for s in sources:
        print(f"  {s['name']:<16} {s['budget']/1e9:>5.2f}B  {s['repo']} [{s['config']}]")
    print(f"  target total     {args.tokens/1e9:>5.2f}B tokens   vocab {args.vocab_size}")
    print(f"  output           {out.resolve()}")
    print("=" * 72)

    writers = {
        "train": BinWriter(out / "train_ids.bin", out / "train_mask.bin",
                           sum(v["train"] for v in state["sources"].values()),
                           state["write_mask"]),
        "val": BinWriter(out / "val_ids.bin", out / "val_mask.bin",
                         sum(v["val"] for v in state["sources"].values()),
                         state["write_mask"]),
    }

    tok = None
    buffered = []
    if state["tokenizer_ready"]:
        tok = Tokenizer(tok_path)
        print(f"[tok] reusing {tok_path} (vocab {tok.vocab_size})")
    else:
        print(f"[tok] buffering {TOK_SAMPLE_DOCS} documents to train the tokenizer...")
        with open(corpus_path, "w", encoding="utf-8") as cf:
            for src in sources:
                want = TOK_SAMPLE_DOCS // len(sources)
                got = 0
                for row in open_stream(src, 0):
                    text = (row.get(src["field"]) or "").strip()
                    if len(text) < MIN_DOC_CHARS:
                        continue
                    cf.write(text[:TOK_SAMPLE_CHARS].replace("\n", " ") + "\n")
                    buffered.append((src["name"], text))
                    got += 1
                    if got >= want:
                        break
                state["sources"][src["name"]]["docs"] += got
        print(f"[tok] training SentencePiece on {len(buffered)} documents...")
        model_file = train_tokenizer(corpus_path, out, args.vocab_size)
        tok = Tokenizer(model_file)
        state["tokenizer_ready"] = True
        save_state(state_path, state)
        corpus_path.unlink(missing_ok=True)
        print(f"[tok] done: vocab {tok.vocab_size}")

    def consume(name, text):
        st = state["sources"][name]
        ids = tok.encode(text)
        ids.append(tok.eos_token_id)
        split = "val" if st["docs"] % VAL_EVERY == 0 else "train"
        writers[split].add(ids)
        st["docs"] += 1
        st[split] += len(ids)

    # Documents buffered for tokenizer training are real data: tokenize them
    # first so they are not downloaded twice or silently dropped.
    for name, text in buffered:
        consume(name, text)
    buffered.clear()
    for w in writers.values():
        w.flush()
    save_state(state_path, state)

    t0 = time.time()
    base_total = sum(w.n for w in writers.values())

    # w.n counts tokens already on disk and never goes back down, so comparing it
    # with CHUNK_TOKENS stays true after the first 4M tokens and the state file
    # was rewritten after every document. Save after ~4M *new* tokens instead.
    def written():
        return sum(w.n + len(w.buf) for w in writers.values())
    saved_at = written()
    pbar = tqdm(total=int(args.tokens), initial=base_total, unit="tok", unit_scale=True,
                desc="tokenizing", smoothing=0.05)
    try:
        for src in sources:
            name = src["name"]
            st = state["sources"][name]
            target = src["budget"]
            if st["train"] + st["val"] >= target:
                continue
            retries = 0
            while st["train"] + st["val"] < target:
                try:
                    it = open_stream(src, st["docs"])
                    for row in it:
                        text = (row.get(src["field"]) or "").strip()
                        if len(text) >= MIN_DOC_CHARS:
                            before = writers["train"].n + writers["val"].n
                            consume(name, text)
                            pbar.update(writers["train"].n + writers["val"].n - before)
                        else:
                            st["docs"] += 1   # skipped rows still advance the stream
                        if written() - saved_at >= CHUNK_TOKENS:
                            for w in writers.values():
                                w.flush()
                            save_state(state_path, state)
                            saved_at = written()
                        if st["train"] + st["val"] >= target:
                            break
                    break
                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    retries += 1
                    if retries > MAX_RETRIES:
                        raise SystemExit(f"[{name}] giving up after {retries} retries: {exc}\n"
                                         "Progress is saved; rerun to continue.")
                    for w in writers.values():
                        w.flush()
                    save_state(state_path, state)
                    saved_at = written()
                    wait = min(60, 2 ** retries)
                    pbar.write(f"[{name}] stream error ({type(exc).__name__}), "
                               f"retry {retries}/{MAX_RETRIES} in {wait}s")
                    time.sleep(wait)
            pbar.write(f"[{name}] {(st['train']+st['val'])/1e9:.3f}B tokens "
                       f"from {st['docs']:,} documents")
    except KeyboardInterrupt:
        print("\n[data] interrupted, saving progress...")
    finally:
        pbar.close()
        for w in writers.values():
            w.close()
        save_state(state_path, state)

    train_tokens = writers["train"].n
    val_tokens = writers["val"].n
    meta = {
        "vocab_size": tok.vocab_size,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "phase": "pretrain",
        "masked": False,
        "block_size_hint": 1024,
        "sources": {s["name"]: state["sources"][s["name"]] for s in sources},
    }
    with open(out / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    elapsed = time.time() - t0
    print("\n" + "=" * 72)
    print("PRETRAIN DATA READY")
    print("=" * 72)
    print(f"  train tokens   {train_tokens:,}")
    print(f"  val tokens     {val_tokens:,}")
    print(f"  vocab          {tok.vocab_size}")
    print(f"  elapsed        {elapsed/3600:.2f} h")
    ids_gb = (train_tokens + val_tokens) * 4 / 1e9
    print(f"  disk           {ids_gb:.1f} GB ids" +
          (f" + {ids_gb:.1f} GB mask" if state["write_mask"] else " (no mask files)"))
    print("\nNext: back up the old SFT checkpoints, then pretrain WITHOUT --resume:")
    print("  python train.py --preset medium --batch-size 4 --accum-steps 8 \\")
    print(f"      --lr 6e-4 --epochs 1 --eval-every 500 --checkpoint selective --data-dir {shlex.quote(str(out))}")
    print("=" * 72)


if __name__ == "__main__":
    main()