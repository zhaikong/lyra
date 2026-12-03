# chat.py terminal chat for an exported Lyra release
"""Ollama-style REPL against release/lyra-326m-instruct.

History is rebuilt into the training format each turn and trimmed from the
front when it would overflow the window, so the context gauge never lies about
what the model can actually see.

Weights stay fp32 and the forward pass runs under autocast, matching how
instruct.py sampled during training. Casting the module itself to bf16 would
also cast the RMSNorm reductions, which is a different computation.
"""
import utils.http_session
import utils.transport
import utils.session
import argparse
import dataclasses
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from data import Tokenizer
from model import GPT, GPTConfig

try:
    import readline
except ImportError:
    readline = None

DEFAULTS = {
    "model_dir": "release/lyra-326m-instruct",
    "device": "auto",
    "dtype": "bfloat16",
    "max_new_tokens": 160,
    "temperature": 0.7,
    "top_k": 40,
    "top_p": 0.9,
    "repetition_penalty": 1.15,
    "seed": None,
    "stream": True,
    "system": "",
    "color": True,
}

TEAL, AMBER, CREAM, DIM, RED = 30, 178, 252, 240, 167


class Ink:
    def __init__(self, on):
        self.on = on

    def __call__(self, n, s):
        return f"\033[38;5;{n}m{s}\033[0m" if self.on else s


def load_config(path):
    p = Path(path)
    if p.exists():
        cfg = dict(DEFAULTS)
        cfg.update(json.loads(p.read_text(encoding="utf-8")))
        return cfg, False
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(DEFAULTS, indent=2) + "\n", encoding="utf-8")
    return dict(DEFAULTS), True


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_release(model_dir, device):
    d = Path(model_dir)
    for need in ("config.json", "model.safetensors", "tok.model"):
        if not (d / need).exists():
            raise SystemExit(f"missing {d / need}")
    raw = json.loads((d / "config.json").read_text(encoding="utf-8"))
    tied = raw.pop("tied_keys", [])
    fields = {f.name for f in dataclasses.fields(GPTConfig)}
    cfg = GPTConfig(**{k: v for k, v in raw.items() if k in fields})

    model = GPT(cfg)
    sd = {k: v.float() for k, v in load_file(str(d / "model.safetensors")).items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    allowed = {k for k, _ in tied}
    if unexpected or set(missing) - allowed:
        raise SystemExit(f"weight mismatch: unexpected={unexpected} "
                         f"missing={sorted(set(missing) - allowed)}")
    tok = Tokenizer(d / "tok.model")
    if tok.vocab_size != cfg.vocab_size:
        raise SystemExit(f"vocab mismatch: tokenizer {tok.vocab_size} vs config {cfg.vocab_size}")
    model.to(device).eval()
    return model, tok, cfg


def build_prompt(tok, history, user_text, system, block, reserve):
    """Return (ids, kept_history, dropped_pairs, trimmed_user_tokens)."""
    budget = max(16, block - reserve - 2)
    hist = list(history)

    def render(h, uids):
        ids, folded = [], False
        for t in h:
            if t["role"] == "user":
                text = t["content"]
                if system and not folded:
                    text, folded = system + "\n\n" + text, True
                ids.append(tok.user_token_id)
                ids.extend(tok.encode(text))
            else:
                ids.append(tok.assistant_token_id)
                ids.extend(tok.encode(t["content"]))
                ids.append(tok.eos_token_id)
        ids.append(tok.user_token_id)
        ids.extend(uids)
        ids.append(tok.assistant_token_id)
        return ids

    def current(h):
        # system folds onto the first user turn, as sft_data.py did for the
        # public sources; it moves forward when older turns are dropped
        fold = system and not any(t["role"] == "user" for t in h)
        return tok.encode(system + "\n\n" + user_text if fold else user_text)

    dropped = 0
    uids = current(hist)
    ids = render(hist, uids)
    while len(ids) > budget and len(hist) >= 2:
        hist = hist[2:]
        dropped += 1
        uids = current(hist)
        ids = render(hist, uids)

    trimmed = 0
    if len(ids) > budget:
        over = len(ids) - budget
        trimmed = min(over, max(0, len(uids) - 1))
        if trimmed:
            uids = uids[trimmed:]
            ids = render(hist, uids)
    if len(ids) > budget:
        ids = ids[-budget:]
    return ids, hist, dropped, trimmed


@torch.no_grad()
def respond(model, tok, prompt_ids, block, device, settings, emit):
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    stop = {tok.eos_token_id, tok.user_token_id}
    out, printed = [], ""
    amp = (torch.autocast("cuda", dtype=getattr(torch, settings["dtype"]))
           if device.type == "cuda" and settings["dtype"] != "float32"
           else torch.autocast("cpu", enabled=False))
    t0 = time.time()
    interrupted = False
    try:
        for _ in range(int(settings["max_new_tokens"])):
            with amp:
                logits, _ = model(idx[:, -block:])
            s = logits[0, -1, :].float()

            rp = float(settings["repetition_penalty"])
            if rp != 1.0:
                seen = torch.unique(idx[0])
                v = s[seen]
                s[seen] = torch.where(v > 0, v / rp, v * rp)

            temp = float(settings["temperature"])
            if temp <= 0:
                nxt = torch.argmax(s).view(1)
            else:
                s = s / temp
                k = int(settings["top_k"])
                if k > 0:
                    kth = torch.topk(s, min(k, s.size(-1))).values[-1]
                    s = torch.where(s < kth, torch.full_like(s, float("-inf")), s)
                p = float(settings["top_p"])
                if 0 < p < 1:
                    srt, order = torch.sort(s, descending=True)
                    probs = F.softmax(srt, dim=-1)
                    drop = (torch.cumsum(probs, dim=-1) - probs) > p
                    srt = torch.where(drop, torch.full_like(srt, float("-inf")), srt)
                    s = torch.empty_like(s).scatter_(0, order, srt)
                nxt = torch.multinomial(F.softmax(s, dim=-1), 1).view(1)

            tid = int(nxt.item())
            if tid in stop:
                break
            out.append(tid)
            idx = torch.cat([idx, nxt.view(1, 1)], dim=1)
            if emit:
                text = tok.decode(out)
                # byte-fallback pieces can rewrite the prefix; hold output until
                # the decode is a strict extension so nothing prints garbled
                if text.startswith(printed) and len(text) > len(printed):
                    emit(text[len(printed):])
                    printed = text
    except KeyboardInterrupt:
        interrupted = True

    text = tok.decode(out)
    if emit and text.startswith(printed) and len(text) > len(printed):
        emit(text[len(printed):])
    return text, len(out), time.time() - t0, interrupted


def gauge(ink, block, n_prompt, reserve, turns):
    free = max(0, block - n_prompt - reserve)
    width = max(20, min(shutil.get_terminal_size().columns - 34, 46))
    seg = [int(width * n_prompt / block), int(width * reserve / block)]
    seg[0] = min(seg[0], width)
    seg[1] = min(seg[1], width - seg[0])
    rest = width - seg[0] - seg[1]
    bar = ink(TEAL, "█" * seg[0]) + ink(AMBER, "▓" * seg[1]) + ink(DIM, "░" * rest)
    pct = 100 * n_prompt / block
    return (f"{bar} {ink(CREAM, f'{n_prompt}')} prompt "
            f"{ink(AMBER, str(reserve))} reply {ink(DIM, f'{free} free')} "
            f"{ink(DIM, f'{pct:.0f}% · {turns} turns')}")


def header(ink, model, cfg, device, settings, model_dir):
    n = sum(p.numel() for p in model.parameters())
    vram = ""
    if device.type == "cuda":
        free_b, total_b = torch.cuda.mem_get_info()
        vram = f" · vram {(total_b - free_b) / 1e9:.2f}/{total_b / 1e9:.2f} GB"
    w = max(52, min(shutil.get_terminal_size().columns - 2, 76))
    title = f" {Path(model_dir).name} "
    top = ink(DIM, "╭") + ink(TEAL, f"─{title}") + ink(DIM, "─" * max(0, w - 4 - len(title)) + "╮")
    bot = ink(DIM, "╰" + "─" * (w - 2) + "╯")
    line1 = f"{ink(DIM,'params')} {ink(CREAM, f'{n:,}')}  {ink(DIM,'ctx')} {ink(CREAM, str(cfg.block_size))}  {ink(DIM,'vocab')} {ink(CREAM, str(cfg.vocab_size))}"
    line2 = f"{ink(DIM,'device')} {ink(CREAM, str(device))}  {ink(DIM,'dtype')} {ink(CREAM, settings['dtype'])}{ink(DIM, vram)}"
    pad = lambda s, n: s + " " * max(0, n - len(__import__('re').sub(r'\033\[[0-9;]*m', '', s)))
    return "\n".join([top, ink(DIM, "│") + pad(line1, w - 2) + ink(DIM, "│"),
                      ink(DIM, "│") + pad(line2, w - 2) + ink(DIM, "│"), bot])


HELP = """commands
  /help              this list
  /reset             clear history, keep settings
  /ctx               context breakdown
  /config            show current settings
  /set KEY VALUE     change a setting, e.g. /set temperature 0.4
  /saveconfig        write current settings back to the config file
  /model DIR         load another release (base vs instruct)
  /retry             regenerate the last reply
  /save PATH         write the transcript as JSON
  /exit              quit (Ctrl+D also works)"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="chat.json")
    ap.add_argument("--model", default=None)
    ap.add_argument("--no-color", action="store_true")
    args = ap.parse_args()

    settings, seeded = load_config(args.config)
    if args.model:
        settings["model_dir"] = args.model
    color = settings["color"] and sys.stdout.isatty() and not args.no_color
    ink = Ink(color)
    device = pick_device(settings["device"])
    if settings["seed"] is not None:
        torch.manual_seed(int(settings["seed"]))
    if readline:
        readline.set_history_length(500)

    model, tok, cfg = load_release(settings["model_dir"], device)
    history = []
    last_user = None

    print(header(ink, model, cfg, device, settings, settings["model_dir"]))
    if seeded:
        print(ink(DIM, f"wrote default config to {args.config}"))
    print(ink(DIM, "/help for commands, /exit to quit"))

    while True:
        try:
            line = input("\n" + ink(AMBER, "you › ")).strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if not line:
            continue

        if line.startswith("/"):
            parts = line[1:].split(None, 2)
            cmd = parts[0].lower() if parts else ""
            if cmd in ("exit", "quit", "q"):
                break
            if cmd == "help":
                print(ink(DIM, HELP))
            elif cmd == "reset":
                history, last_user = [], None
                print(ink(DIM, "history cleared"))
            elif cmd == "ctx":
                turns = len(history) // 2
                hist_ids = build_prompt(tok, history, "", settings["system"],
                                        cfg.block_size, int(settings["max_new_tokens"]))[0]
                print(ink(DIM, gauge(ink, cfg.block_size, len(hist_ids) - 2,
                                     int(settings["max_new_tokens"]), turns)))
            elif cmd == "config":
                print(ink(DIM, json.dumps(settings, indent=2)))
            elif cmd == "saveconfig":
                Path(args.config).write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
                print(ink(DIM, f"saved {args.config}"))
            elif cmd == "set" and len(parts) == 3:
                key, val = parts[1], parts[2]
                if key not in DEFAULTS:
                    print(ink(RED, f"unknown setting: {key}"))
                else:
                    ref = DEFAULTS[key]
                    try:
                        if isinstance(ref, bool):
                            settings[key] = val.lower() in ("1", "true", "yes", "on")
                        elif isinstance(ref, int) and not isinstance(ref, bool):
                            settings[key] = int(val)
                        elif isinstance(ref, float):
                            settings[key] = float(val)
                        elif ref is None:
                            settings[key] = None if val.lower() in ("none", "null") else int(val)
                        else:
                            settings[key] = val
                        print(ink(DIM, f"{key} = {settings[key]}"))
                    except ValueError:
                        print(ink(RED, f"bad value for {key}: {val}"))
            elif cmd == "model" and len(parts) >= 2:
                try:
                    model, tok, cfg = load_release(parts[1], device)
                    settings["model_dir"] = parts[1]
                    history, last_user = [], None
                    print(header(ink, model, cfg, device, settings, parts[1]))
                except SystemExit as exc:
                    print(ink(RED, str(exc)))
            elif cmd == "retry" and last_user:
                line = last_user
            elif cmd == "save" and len(parts) >= 2:
                Path(parts[1]).write_text(json.dumps(history, indent=2), encoding="utf-8")
                print(ink(DIM, f"wrote {parts[1]}"))
            else:
                print(ink(RED, "unknown or incomplete command, /help"))
            if cmd != "retry" or not last_user:
                continue

        reserve = int(settings["max_new_tokens"])
        ids, history, dropped, trimmed = build_prompt(
            tok, history, line, settings["system"], cfg.block_size, reserve)
        last_user = line
        if dropped:
            print(ink(DIM, f"dropped {dropped} oldest turn pair(s) to fit the window"))
        if trimmed:
            print(ink(RED, f"your message was trimmed by {trimmed} tokens from the front"))

        print(ink(DIM, gauge(ink, cfg.block_size, len(ids), reserve, len(history) // 2)))
        sys.stdout.write(ink(TEAL, "lyra › "))
        sys.stdout.flush()
        emit = (lambda s: (sys.stdout.write(s), sys.stdout.flush())) if settings["stream"] else None
        text, n_gen, dt, interrupted = respond(
            model, tok, ids, cfg.block_size, device, settings, emit)
        if not settings["stream"]:
            sys.stdout.write(text)
        print()
        if interrupted:
            print(ink(RED, "(interrupted, partial reply kept)"))
        rate = n_gen / dt if dt > 0 else 0
        print(ink(DIM, f"{n_gen} tokens · {dt:.1f}s · {rate:.0f} tok/s"))
        history.append({"role": "user", "content": line})
        history.append({"role": "assistant", "content": text})

    print(ink(DIM, "bye"))


if __name__ == "__main__":
    main()
