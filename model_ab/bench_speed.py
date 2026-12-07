"""Pomiar przepustowosci (tok/s) na losowych tokenach, bez danych: kalibracja przed oplaceniem calej macierzy.

Uruchom na wynajetej instancji zaraz po starcie (kilka minut, z kompilacja): wynik zastepuje zalozone MFU.
Wypisuje tok/s, MFU wzgledem podanego szczytu i prognoze godzin dla macierzy 4 x 3.
"""

from __future__ import annotations

import argparse
import time

import torch

from .budget import ModelShape, hours_on_gpu, run_flops
from .estimate import BPT
from .model import LM, Config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--micro-bs", type=int, default=16)
    ap.add_argument("--vocab", type=int, default=65536)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--peak-tflops", type=float, default=0.0, help="szczyt bf16 danego GPU do obliczenia MFU (opcjonalnie)")
    ap.add_argument("--budget-gb", type=float, default=2.0)
    ap.add_argument("--n-gpu", type=int, default=1, help="ile GPU bedzie pracowac rownolegle (przebiegi niezalezne)")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--json", default="", help="zapisz wynik (tok/s, pamiec, prognoza) do pliku JSON")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = Config(vocab=a.vocab)
    model = LM(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=(dev == "cuda"))
    fn = torch.compile(model.loss_sum) if (dev == "cuda" and not a.no_compile) else model.loss_sum
    x = torch.randint(0, a.vocab, (a.micro_bs, cfg.ctx), device=dev)
    y = torch.randint(0, a.vocab, (a.micro_bs, cfg.ctx), device=dev)
    amp = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else torch.autocast(device_type="cpu", enabled=False)

    def step() -> None:
        with amp:
            loss = fn(x, y)
        (loss / x.numel()).backward()
        opt.step(); opt.zero_grad(set_to_none=True)

    for _ in range(3):  # kompilacja i rozgrzewka
        step()
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(a.steps):
        step()
    if dev == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    tok_s = a.steps * x.numel() / dt
    shape = ModelShape(vocab=a.vocab)
    fl_tok = shape.train_flops_per_token()
    mfu = tok_s * fl_tok / (a.peak_tflops * 1e12) if a.peak_tflops else float("nan")
    mem = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else float("nan")
    print(f"urzadzenie={dev} micro_bs={a.micro_bs} tok/s={tok_s:,.0f} MFU={mfu:.3f} pamiec_szczyt={mem:.1f} GiB")
    total_flops = sum(run_flops(shape, a.budget_gb * 1e9, BPT[n]) for n in ("ours-def64", "ania-tok64k", "slayer-v8", "ours-nosuper64")) * 3
    hours = total_flops / fl_tok / tok_s / 3600.0 / a.n_gpu
    if a.json:
        import json
        from pathlib import Path
        Path(a.json).write_text(json.dumps({"device": dev, "vocab": a.vocab, "micro_bs": a.micro_bs, "tok_s_per_gpu": tok_s, "mfu": mfu,
                                            "mem_gib": mem, "n_gpu": a.n_gpu, "bf16": dev == "cuda", "compiled": dev == "cuda" and not a.no_compile,
                                            "torch": torch.__version__, "forecast_hours": hours}))
    print(f"prognoza macierzy 4 x 3 ({a.budget_gb} GB) przy tej przepustowosci: {hours:.1f} h zegarowo na {a.n_gpu} GPU (bez startu)")


if __name__ == "__main__":
    main()
