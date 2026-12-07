"""Demon statusu i strazy kosztu E-005 (dziala na podzie, tylko stdlib).

Co ~60 s zapisuje $ROOT/status.json (faza, tokenizer, ziarno, krok, tok/s, strata, ETA, GPU, czas, koszt, ostatni blad),
a po kalibracji pilnuje limitu kosztu: znany $/h (E005_USD_PER_H) x czas od startu. Przy projekcji ponad limit:
1) najpierw rezygnuje z ramienia 128k (plik SKIP_EXTRA), 2) jesli dalej ponad limit lub wydatek >= 95% limitu: plik STOP
(train.py zapisuje ckpt.pt i konczy, run_all nie startuje nowych przebiegow). Instancji NIE niszczy: decyduje koordynator.

Uruchomienie: python -m model_ab.status --root /workspace/e005 --usd-per-h 1.2 --usd-limit 30
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

GUARD_FRAC = 0.97       # projekcja ponad 97% limitu = dzialanie
HARD_SPENT_FRAC = 0.95  # wydatek ponad 95% limitu = STOP bez wzgledu na projekcje
# koszt FLOPs na token 128k wzgledem 64k (6 x N razem + uwaga: ~1,31x), z docs/e005-plan-modele.md sekcja 7
VOCAB_COST = {"128": 1.31}


def read_json(p: Path, default=None):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def tail_jsonl(p: Path, n: int = 400) -> list[dict]:
    try:
        with open(p, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 200_000))
            lines = f.read().decode("utf-8", "ignore").splitlines()[-n:]
    except Exception:
        return []
    out = []
    for ln in lines:
        try:
            out.append(json.loads(ln))
        except Exception:
            pass
    return out


def gpu_info() -> list[dict]:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        out = []
        for ln in r.stdout.strip().splitlines():
            i, u, mu, mt, t, pw = [x.strip() for x in ln.split(",")]
            out.append({"gpu": int(i), "util": float(u), "mem_used_mb": float(mu), "mem_total_mb": float(mt), "temp": t, "power_w": pw})
        return out
    except Exception:
        return []


def last_error(root: Path) -> str:
    best, best_m = "", 0.0
    for lf in (root / "logs").glob("*.log"):
        try:
            m = lf.stat().st_mtime
            if m < best_m:
                continue
            for ln in reversed(lf.read_text(errors="ignore").splitlines()[-300:]):
                if any(k in ln for k in ("BLAD", "Traceback", "Error", "error:", "NIEDOBOR", "CUDA out of memory", "Killed")):
                    best, best_m = f"{lf.name}: {ln.strip()[:300]}", m
                    break
        except Exception:
            pass
    return best


def plan_runs(root: Path, tokenizers: list[str], seeds: list[int], extra: list[str], skip_extra: bool) -> list[dict]:
    runs = []
    for s in seeds:
        for t in tokenizers + ([] if skip_extra else extra):
            meta = read_json(root / "tok" / t / "meta.json", {}) or {}
            tokens = meta.get("train_tokens")
            done = (root / "runs" / t / f"s{s}" / "DONE").exists()
            frac = 1.0 if done else 0.0
            if not done:
                recs = tail_jsonl(root / "runs" / t / f"s{s}" / "train_log.jsonl", 60)
                steps = next((r["start"]["steps"] for r in recs if "start" in r), None)
                if not steps:
                    st = read_json(root / "runs" / t / f"s{s}" / "start.json")
                    steps = st and st.get("steps")
                last = [r for r in recs if "step" in r and "loss_nats_tok" in r]
                if steps and last:
                    frac = min(1.0, (last[-1]["step"] + 1) / steps)
            runs.append({"tokenizer": t, "seed": s, "tokens": tokens, "frac": frac, "done": done,
                         "weight": next((w for k, w in VOCAB_COST.items() if k in t), 1.0)})
    return runs


def snapshot(root: Path, usd_per_h: float, usd_limit: float, now: float | None = None) -> dict:
    now = now or time.time()
    env = os.environ.get
    tokenizers = env("E005_TOKENIZERS", "ours-def64 ania-tok64k slayer-v8 ours-nosuper64").split()
    extra = env("E005_EXTRA_TOKENIZERS", "").split()
    seeds = [int(x) for x in env("E005_SEEDS", "1 2 3").split()]
    if env("E005_START_EPOCH"):
        start = float(env("E005_START_EPOCH"))
    elif (root / "START_TS").exists():
        start = float((root / "START_TS").read_text().strip())
    else:
        start = now
    elapsed_h = (now - start) / 3600.0
    spent = elapsed_h * usd_per_h
    phase = read_json(root / "phase.json", {}) or {}
    gpus = gpu_info()
    n_gpu = max(1, len(gpus)) if gpus else int(env("E005_NGPU", "1"))
    skip_extra = (root / "SKIP_EXTRA").exists()
    stop = (root / "STOP").exists()

    # aktywne przebiegi: dzienniki treningu zmieniane w ostatnich 3 minutach (pilot i macierz)
    active = []
    for lg in list((root / "runs").glob("*/s*/train_log.jsonl")) + list((root / "pilot").glob("*/lr*/train_log.jsonl")):
        try:
            if now - lg.stat().st_mtime > 180:
                continue
        except OSError:
            continue
        recs = tail_jsonl(lg, 400)
        steps_rec = [r for r in recs if "step" in r and "loss_nats_tok" in r]
        start_rec = next((r["start"] for r in recs if "start" in r), {})
        if not steps_rec:
            continue
        r = steps_rec[-1]
        evals = [x["eval"] for x in recs if "eval" in x]
        active.append({"run": f"{lg.parent.parent.name}/{lg.parent.name}", "step": r["step"], "steps": start_rec.get("steps"),
                       "tok_s": r.get("tok_s"), "loss_nats_tok": r["loss_nats_tok"], "train_bpb_est": r.get("train_bpb_est"),
                       "lr": r.get("lr"), "last_eval_bpb": (evals[-1].get("weighted_bpb_publiczne_rowne") if evals else None)})
    rates = [a["tok_s"] for a in active if a["tok_s"] and "128" not in a["run"]]
    rate = (sum(rates) / len(rates)) if rates else None
    calib = read_json(root / "calib64.json") or read_json(root / "calib.json")
    if rate is None and calib:
        rate = calib.get("tok_s_per_gpu")

    # pozostala praca w jednostkach "przebieg 64k x tokeny"
    runs = plan_runs(root, tokenizers, seeds, extra, skip_extra)
    default_tokens = float(env("E005_TOKENS_PER_RUN", "0") or 0) or None
    remaining_tok = 0.0
    for r in runs:
        tk = r["tokens"] or default_tokens
        if tk:
            remaining_tok += tk * (1 - r["frac"]) * r["weight"]
    if env("E005_PILOT", "1") == "1" and not (root / "lr.txt").exists() and default_tokens:
        remaining_tok += 1.5 * default_tokens  # 2 tokenizery x 3 LR x ~0,25 przebiegu
    overhead_h = float(env("E005_OVERHEAD_H", "0.75")) if phase.get("phase") in (None, "start", "calib", "data") else 0.0
    remaining_h = (remaining_tok / (rate * n_gpu) / 3600.0 + overhead_h) if rate and remaining_tok else None
    projected = (elapsed_h + remaining_h) * usd_per_h if remaining_h is not None else None

    guard, actions = "ok", []
    calibrated = calib is not None
    if spent >= HARD_SPENT_FRAC * usd_limit and not stop:
        (root / "STOP").write_text(f"wydatek {spent:.2f} >= {HARD_SPENT_FRAC:.0%} limitu {usd_limit}\n"); stop = True
        guard = "STOP: wydatek"; actions.append("STOP (wydatek)")
    elif calibrated and projected is not None and projected > GUARD_FRAC * usd_limit:
        if extra and not skip_extra:
            (root / "SKIP_EXTRA").write_text(f"projekcja {projected:.2f} > limit\n"); skip_extra = True
            actions.append("SKIP_EXTRA (rezygnacja z 128k)")
            guard = "warn: pominieto 128k"
        elif not stop:
            (root / "STOP").write_text(f"projekcja {projected:.2f} USD > {GUARD_FRAC:.0%} limitu {usd_limit}\n"); stop = True
            guard = "STOP: projekcja"; actions.append("STOP (projekcja)")
    if stop:
        guard = guard if guard.startswith("STOP") else "STOP"

    first = active[0] if active else {}
    eta_h = remaining_h
    st = {
        "ts": int(now), "ts_iso": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
        "phase": phase.get("phase", "start"), "phase_detail": phase.get("detail", ""),
        "tokenizer_seed": first.get("run", ""), "step": first.get("step"), "steps": first.get("steps"),
        "tok_s": first.get("tok_s"), "loss_nats_tok": first.get("loss_nats_tok"), "train_bpb_est": first.get("train_bpb_est"),
        "active_runs": active,
        "done_runs": sum(1 for r in runs if r["done"]), "planned_runs": len(runs),
        "eta_h": round(eta_h, 2) if eta_h is not None else None,
        "gpus": gpus, "gpu_util_mean": round(sum(g["util"] for g in gpus) / len(gpus), 1) if gpus else None,
        "elapsed_h": round(elapsed_h, 3), "usd_per_h": usd_per_h, "usd_spent_est": round(spent, 2),
        "usd_projected_total": round(projected, 2) if projected is not None else None, "usd_limit": usd_limit,
        "guard": guard, "guard_actions": actions, "stop": stop, "skip_extra": skip_extra,
        "last_error": last_error(root),
    }
    return st


def write_status(root: Path, st: dict) -> None:
    tmp = root / "status.json.tmp"
    tmp.write_text(json.dumps(st, indent=1))
    os.replace(tmp, root / "status.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.environ.get("E005_ROOT", "/workspace/e005"))
    ap.add_argument("--usd-per-h", type=float, default=float(os.environ.get("E005_USD_PER_H", "0") or 0))
    ap.add_argument("--usd-limit", type=float, default=float(os.environ.get("E005_USD_LIMIT", "30") or 30))
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    if a.usd_per_h <= 0:
        raise SystemExit("podaj --usd-per-h albo E005_USD_PER_H (znany koszt godzinowy instancji)")
    while True:
        try:
            write_status(root, snapshot(root, a.usd_per_h, a.usd_limit))
        except Exception as e:  # demon nie moze paść przez jeden zly odczyt
            (root / "status_error.txt").write_text(f"{time.time()}: {e!r}\n")
        if a.once:
            break
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
