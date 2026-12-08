"""Pomiar przepustowosci (tok/s) JEDNEJ karty na losowych tokenach, bez danych: kalibracja przed oplaceniem calej macierzy.

Uruchom na wynajetej instancji zaraz po starcie, na jednej karcie (reszta kart w tym czasie przygotowuje dane): wynik
zastepuje zalozone MFU. `--micro-bs 32,16,8,4` probuje kolejno (od najwiekszego) i bierze pierwszy, ktory miesci sie w pamieci.
Wypisuje tok/s, MFU wzgledem podanego szczytu i prognoze zegarowa kolejki 12 przebiegow na N kartach (kazdy przebieg = jedna karta).
"""

from __future__ import annotations

import argparse
import time

import torch

from .budget import ModelShape, queue_schedule, run_flops, run_tokens
from .estimate import BPT
from .model import LM, Config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--micro-bs", default="16", help="jedna wartosc albo lista od najwiekszej, np. 32,16,8,4 (pierwsza bez OOM)")
    ap.add_argument("--vocab", type=int, default=65536)
    ap.add_argument("--d-model", type=int, default=512, help="rozmiar modelu jak w train.py (preset z run_all.sh: python -m model_ab.budget args <preset>)")
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--d-ff", type=int, default=1792)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--peak-tflops", type=float, default=0.0, help="szczyt bf16 danego GPU do obliczenia MFU (opcjonalnie)")
    ap.add_argument("--budget-gb", type=float, default=1.5)
    ap.add_argument("--n-gpu", type=int, default=1, help="ile GPU bedzie pracowac rownolegle (przebiegi niezalezne)")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--json", default="", help="zapisz wynik (tok/s, pamiec, prognoza) do pliku JSON")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = Config(vocab=a.vocab, d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads, d_ff=a.d_ff)

    def measure(mbs: int) -> tuple[float, float]:
        model = LM(cfg).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=(dev == "cuda"))
        fn = torch.compile(model.loss_sum) if (dev == "cuda" and not a.no_compile) else model.loss_sum
        x = torch.randint(0, a.vocab, (mbs, cfg.ctx), device=dev)
        y = torch.randint(0, a.vocab, (mbs, cfg.ctx), device=dev)
        amp = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else torch.autocast(device_type="cpu", enabled=False)

        def step() -> None:
            with amp:
                loss = fn(x, y)
            (loss / x.numel()).backward()
            opt.step(); opt.zero_grad(set_to_none=True)

        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for _ in range(3):  # kompilacja i rozgrzewka
            step()
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(a.steps):
            step()
        if dev == "cuda":
            torch.cuda.synchronize()
        mem = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else float("nan")
        return a.steps * x.numel() / (time.time() - t0), mem

    chosen, tok_s, mem = 0, 0.0, float("nan")
    for mbs in [int(v) for v in str(a.micro_bs).split(",")]:
        try:
            tok_s, mem = measure(mbs)
            chosen = mbs
            break
        except torch.OutOfMemoryError:
            print(f"micro_bs={mbs}: brak pamieci, probuje mniejszy", flush=True)
            torch.cuda.empty_cache()
    if not chosen:
        raise SystemExit("zaden micro-bs sie nie miesci w pamieci")
    a.micro_bs = chosen
    shape = ModelShape(d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads, d_ff=a.d_ff, vocab=a.vocab)
    fl_tok = shape.train_flops_per_token()
    mfu = tok_s * fl_tok / (a.peak_tflops * 1e12) if a.peak_tflops else float("nan")
    print(f"urzadzenie={dev} micro_bs={a.micro_bs} tok/s={tok_s:,.0f} MFU={mfu:.3f} pamiec_szczyt={mem:.1f} GiB")
    names = ("ours-def64", "ania-tok64k", "slayer-v8", "ours-nosuper64")
    durs = [run_tokens(a.budget_gb * 1e9, BPT[n]) / tok_s / 3600.0 for _ in range(3) for n in names]  # seed-major, jak w kolejce run_all.sh
    hours, _ = queue_schedule(durs, a.n_gpu)
    one_run_h = sum(durs) / len(durs)
    hours128 = run_tokens(a.budget_gb * 1e9, BPT["ours-def128"]) / tok_s / 3600.0 if a.vocab > 100_000 else None
    if a.json:
        import json
        from pathlib import Path
        Path(a.json).write_text(json.dumps({"device": dev, "vocab": a.vocab, "micro_bs": a.micro_bs, "tok_s_per_gpu": tok_s, "mfu": mfu,
                                            "mem_gib": mem, "model": {"d_model": a.d_model, "n_layers": a.n_layers, "n_heads": a.n_heads, "d_ff": a.d_ff}, "n_gpu": a.n_gpu, "bf16": dev == "cuda", "compiled": dev == "cuda" and not a.no_compile,
                                            "torch": torch.__version__, "forecast_hours": hours, "one_run_hours": one_run_h,
                                            "run_hours_128k": hours128}))
    if a.vocab > 100_000:
        print(f"jeden przebieg 128k ({a.budget_gb} GB) przy tej przepustowosci: {hours128:.2f} h na jednej karcie")
    else:
        print(f"prognoza kolejki 12 przebiegow ({a.budget_gb} GB, jeden na karte) przy tej przepustowosci: {hours:.2f} h zegarowo na {a.n_gpu} kartach "
              f"(jeden przebieg srednio {one_run_h:.2f} h; bez startu, pilota i 128k)")


if __name__ == "__main__":
    main()
