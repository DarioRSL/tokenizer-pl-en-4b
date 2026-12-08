"""Benchmarki zadaniowe malych modeli (zero-shot, log-prawdopodobienstwo) i parowane porownanie dwoch ramion.

Dwa podpolecenia:
  run      ocena final.pt (wiele naraz) na zadaniach z katalogu przygotowanego przez model_ab.bench_data -> JSON per model
  compare  porownanie dwoch ramion (np. P42 vs P42ns) na tych samych przykladach, z regula "rozrzut miedzy ziarnami"

KONWENCJA TOKENIZACJI (identyczna z prepare_tokens.py / evaluate.py): sekwencja = [BOS] + encode(tekst, add_special_tokens=False), bez EOS,
jeden przyklad = jeden dokument; kontekst dluzszy niz ctx modelu jest obcinany z LEWEJ (BOS zostaje, nie ma takich przypadkow
w danych: bench_data odrzuca przyklady po BAJTACH). Tekst jest w NFC. Separator (spacja / koniec linii) jest zawsze po stronie odpowiedzi.

REGULA PRZYPISANIA TOKENOW DO ODPOWIEDZI (zadeklarowana przed pierwszym uruchomieniem)
Osobne kodowanie kontekstu i odpowiedzi lamie superslowa na granicy, a "kto placi za token graniczny" krzywi wynik w strone jednego tokenizera.
Dlatego glowna miara jest roznicowa:
    F = tokeny napisu LACZNEGO kontekst+odpowiedz,   C = tokeny samego kontekstu,   d = dlugosc wspolnego prefiksu F i C (po id)
    A = sum_{j >= d} log P(F_j | F_<j)  -  sum_{j >= d} log P(C_j | C_<j)
Poniewaz F[:d] == C[:d], to A = log P(caly napis) - log P(kontekst). Bez superslowa na granicy (C jest prefiksem F) A to dokladnie suma
log P tokenow odpowiedzi. Ranking po A jest rankingiem po P(calego napisu), wiec ACC NIE ZALEZY od konwencji o tokenie granicznym.
Z tego samego A liczone sa: acc (argmax A), acc_byte (argmax A / liczba bajtow UTF-8 odpowiedzi), bpb_odp (-A/ln2 poprawnej odpowiedzi / jej bajty,
suma po przykladach przez sume) oraz ce_choice (srednia po przykladach z -log2 softmax(A po opcjach)[poprawna]; losowo log2(k) tylko przy opcjach
o podobnej dlugosci, bo surowe sumy faworyzuja krotkie opcje, tak samo jak acc). NIE normalizujemy po liczbie tokenow.
ZASTRZEZENIE (wazne dla P42 vs P42ns): A NIE jest neutralna miedzy tokenizerami co do wartosci bezwzglednej. Samodzielny kontekst konczy sie tokenem, ktory
w tokenizacji kanonicznej niesie informacje "dalej nie ma superslowa", wiec log P(C) jest zanizone tylko dla tokenizera z superslowami (a taki sam efekt siedzi
na koncu napisu laczonego F). Czlon od konca kontekstu jest staly w przykladzie, wiec acc i ce_choice (ktore z niego nie korzystaja: roznice miedzy opcjami
go skracaja) sa uczciwe, a bpb_odp i acc_byte (dzielenie przez bajty odpowiedzi, wartosc bezwzgledna A) moga miec przesuniecie tylko po jednej stronie, o nieznanym
znaku, najwieksze przy krotkich odpowiedziach (LAMBADA, ARC). GLOWNA METRYKA CIAGLA do kontrastu P42 vs P42ns to ce_choice; bpb_odp interpretuj ostroznie
i kontroluj znakiem w zadaniach kodu (tam kontekst konczy sie przed znakiem nowej linii, straddle = 0) oraz odsetkiem straddle/ctx_retok.
Regula uproszczona, tylko jako kontrola wrazliwosci (pola *_off): do odpowiedzi nalezy kazdy token F, ktorego offset KONCOWY (w znakach)
jest > granicy kontekstu; token przecinajacy granice (poczatek < granica < koniec) jest liczony w CALOSCI do odpowiedzi (przecenia koszt odpowiedzi
o koszt konca kontekstu). Raportujemy odsetek kandydatow z takim tokenem (straddle) i odsetek, gdzie kontekst tokenizuje sie inaczej w F niz osobno (ctx_retok).
LAMBADA: miara glowna = bpb_odp slowa docelowego; acc pomocnicze = zachlanne trafienie WSZYSTKICH tokenow od d (teacher forcing), zalezne od tokenizera.

REGULA DECYZYJNA PORZADKOWANIA (zadeklarowana z gory, uzywana przez `compare`)
Dla metryki M (acc, acc_byte: wyzej = lepiej; bpb_odp, ce_choice: nizej = lepiej): delta = srednia po ziarnach z (M_A - M_B) na parach tego samego ziarna,
rozrzut = max po ramionach z (max - min M po ziarnach tego ramienia). Rozrzut ma byc znany: przy < 2 ziarnach w ramieniu brak werdyktu.
  |delta| < rozrzut                                  -> BRAK ROZNICY (mniejsza niz rozrzut miedzy ziarnami)
  inaczej, jesli znak roznicy nie jest taki sam w kazdej parze ziaren -> NIEJEDNOZNACZNE
  inaczej, jesli 95% przedzial parowanego bootstrapu po przykladach (srednie po ziarnach) obejmuje 0 -> NIEJEDNOZNACZNE
  inaczej                                            -> ROZNICA (ktore ramie lepsze)
Gdy rozrzut z 2 ziaren wyjdzie przypadkiem ~0, pierwsza bramka przepuszcza prawie kazda roznice: wtedy decyduja znak w kazdej parze ziaren i CI (kolejne dwa warunki).
McNemar (dokladny dwustronny) jest podawany per para ziaren jako informacja; werdykt go nie uzywa. Przy wynikach bliskich losowosci spodziewany werdykt to BRAK ROZNICY.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import time
from pathlib import Path

LN2 = math.log(2.0)
BENCH_VERSION = "1"


# ---------------------------------------------------------------------------------------------------------------------
# czysta logika (bez torcha i numpy): przypisanie tokenow, miary, porownanie
# ---------------------------------------------------------------------------------------------------------------------
def common_prefix_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def first_answer_token(offsets: list[tuple[int, int]], boundary: int) -> tuple[int, bool]:
    """Regula uproszczona: (indeks pierwszego tokenu z offsetem koncowym > granica, czy ten token przecina granice).

    `boundary` = liczba ZNAKOW kontekstu (offsety w `tokenizers` sa w znakach, nie w bajtach). Tokeny specjalne o offsecie (0, 0)
    sa pomijane (nie nalezą do tekstu). Zwraca (len(offsets), False), gdy zadny token nie siega poza granice.
    """
    for i, (s, e) in enumerate(offsets):
        if e == 0 and s == 0:
            continue
        if e > boundary:
            return i, s < boundary
    return len(offsets), False


def score_candidate(f_ids: list[int], c_ids: list[int], f_lp: list[float], c_lp: list[float], f_ok: list[bool],
                    offsets: list[tuple[int, int]], boundary: int) -> dict:
    """Wynik jednej opcji z log-prawdopodobienstw tokenow (f_lp[j] = log P(F_j | BOS, F_<j)); patrz regula w docstringu modulu."""
    d = common_prefix_len(f_ids, c_ids)
    if d >= len(f_ids):
        raise ValueError("odpowiedz bez wlasnych tokenow (F jest prefiksem C)")
    a = sum(f_lp[d:]) - sum(c_lp[d:])
    first, straddle = first_answer_token(offsets, boundary)
    return {
        "lp": a, "nt": len(f_ids) - d, "retok": d < len(c_ids), "straddle": straddle,
        "lp_off": sum(f_lp[first:]), "greedy": bool(all(f_ok[d:])),
    }


def _argmax(xs: list[float]) -> int:
    best, bi = -math.inf, 0
    for i, x in enumerate(xs):
        if x > best:
            best, bi = x, i
    return bi


def example_flags(ex: dict, kind: str) -> dict:
    """Binarne trafienia przykladu: acc, acc_byte, acc_off (reguła uproszczona)."""
    if kind == "lambada":
        g = int(ex["gr"][0])
        return {"acc": g, "acc_byte": g, "acc_off": g}
    y = ex["label"]
    return {
        "acc": int(_argmax(ex["lp"]) == y),
        "acc_byte": int(_argmax([l / b for l, b in zip(ex["lp"], ex["nb"])]) == y),
        "acc_off": int(_argmax(ex["lpo"]) == y),
    }


def example_bits(ex: dict) -> tuple[float, int]:
    """(bity poprawnej odpowiedzi, bajty UTF-8 tej odpowiedzi): licznik i mianownik bpb_odp."""
    y = ex["label"]
    return -ex["lp"][y] / LN2, ex["nb"][y]


def example_ce(ex: dict) -> float:
    """-log2 softmax(A po opcjach)[poprawna]: ciagla miara wyboru, w ktorej skraca sie czlon od konca kontekstu. Dla 1 opcji (LAMBADA) = 0."""
    lp = ex["lp"]
    m = max(lp)
    lse = m + math.log(sum(math.exp(x - m) for x in lp))
    return (lse - lp[ex["label"]]) / LN2


def summarize_task(examples: list[dict], kind: str, chance: float) -> dict:
    n = len(examples)
    fl = [example_flags(e, kind) for e in examples]
    bits = sum(example_bits(e)[0] for e in examples)
    byt = sum(example_bits(e)[1] for e in examples)
    acc = sum(f["acc"] for f in fl) / n
    out = {
        "n": n, "chance": chance, "acc": acc, "acc_se": math.sqrt(max(acc * (1 - acc), 1e-12) / n),
        "acc_byte": sum(f["acc_byte"] for f in fl) / n, "acc_off": sum(f["acc_off"] for f in fl) / n,
        "bpb_odp": bits / byt, "ce_choice": sum(example_ce(e) for e in examples) / n,
        "straddle_rate": sum(sum(e["st"]) for e in examples) / sum(len(e["st"]) for e in examples),
        "ctx_retok_rate": sum(sum(e["rt"]) for e in examples) / sum(len(e["rt"]) for e in examples),
        "bpb_ctx": sum(e["ctx_nats"] for e in examples) / LN2 / sum(e["ctx_bytes"] for e in examples),
    }
    groups: dict[str, list[int]] = {}
    for i, e in enumerate(examples):
        if e.get("group"):
            groups.setdefault(e["group"], []).append(i)
    if groups:
        out["by_group"] = {g: {"n": len(ix), "acc": sum(fl[i]["acc"] for i in ix) / len(ix), "acc_byte": sum(fl[i]["acc_byte"] for i in ix) / len(ix),
                               "bpb_odp": sum(example_bits(examples[i])[0] for i in ix) / sum(example_bits(examples[i])[1] for i in ix)}
                           for g, ix in sorted(groups.items())}
    return out


# --- porownanie ------------------------------------------------------------------------------------------------------
METRICS = ("acc", "acc_byte", "bpb_odp", "ce_choice")
LOWER_BETTER = {"bpb_odp", "ce_choice"}


def mcnemar_exact(b: int, c: int) -> float:
    """Dokladny dwustronny test McNemara: b = tylko A trafia, c = tylko B trafia."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0**n)


def paired_bootstrap_mean(diffs: list[float], n_boot: int = 2000, seed: int = 20261208) -> tuple[float, float, float]:
    """Parowany bootstrap po przykladach: srednia roznic z przedzialem 95% (percentyle)."""
    n = len(diffs)
    rng = random.Random(seed)
    pt = sum(diffs) / n
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_boot))
    return pt, means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def paired_bootstrap_ratio(dbits: list[float], nbytes: list[int], n_boot: int = 2000, seed: int = 20261208) -> tuple[float, float, float]:
    """Parowany bootstrap roznicy bpb_odp (A - B): roznica sum bitow / suma bajtow, probkowanie po przykladach."""
    n = len(dbits)
    rng = random.Random(seed)
    pt = sum(dbits) / sum(nbytes)
    vals = []
    for _ in range(n_boot):
        idx = rng.choices(range(n), k=n)
        vals.append(sum(dbits[i] for i in idx) / sum(nbytes[i] for i in idx))
    vals.sort()
    return pt, vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot) - 1]


def verdict(metric: str, delta: float, spread: float | None, signs: list[int], ci: tuple[float, float]) -> str:
    """Regula decyzyjna z docstringu modulu. delta = A - B."""
    if spread is None:
        return "BRAK WERDYKTU (mniej niz 2 ziarna w ramieniu, nieznany rozrzut)"
    if delta == 0:
        return "BRAK ROZNICY (delta = 0)"
    if abs(delta) < spread:
        return "BRAK ROZNICY (|delta| mniejsza niz rozrzut miedzy ziarnami)"
    if len(set(signs)) != 1 or signs[0] == 0:
        return "NIEJEDNOZNACZNE (znak roznicy zmienia sie miedzy parami ziaren)"
    if ci[0] <= 0.0 <= ci[1]:
        return "NIEJEDNOZNACZNE (przedzial bootstrapu obejmuje 0)"
    a_better = (delta < 0) if metric in LOWER_BETTER else (delta > 0)
    return "ROZNICA: A lepsze" if a_better else "ROZNICA: B lepsze"


def _task_vectors(run: dict, task: str) -> dict:
    t = run["tasks"][task]
    kind = t["kind"]
    fl = [example_flags(e, kind) for e in t["examples"]]
    bb = [example_bits(e) for e in t["examples"]]
    return {"ids": [e["id"] for e in t["examples"]], "acc": [f["acc"] for f in fl], "acc_byte": [f["acc_byte"] for f in fl],
            "bits": [b[0] for b in bb], "bytes": [b[1] for b in bb], "ce_choice": [example_ce(e) for e in t["examples"]], "summary": t["summary"]}


def _pair_runs(ra: list[dict], rb: list[dict]) -> list[tuple[dict, dict]]:
    sa = {r["meta"]["seed"]: r for r in ra}
    sb = {r["meta"]["seed"]: r for r in rb}
    common = sorted(set(sa) & set(sb))
    if not common:
        raise SystemExit(f"brak wspolnych ziaren: A {sorted(sa)}, B {sorted(sb)}")
    return [(sa[s], sb[s]) for s in common]


def compare_arms(runs_a: list[dict], runs_b: list[dict], tasks: list[str] | None = None, n_boot: int = 2000) -> dict:
    """Porownanie ramion A i B z listy JSON-ow `run`. Zwraca strukture z tabela per ziarno, zbiorcza i werdyktami."""
    pairs = _pair_runs(runs_a, runs_b)
    common_tasks = sorted(set.intersection(*[set(r["tasks"]) for p in pairs for r in p]))
    tasks = [t for t in (tasks or common_tasks) if t in common_tasks]
    res: dict = {"arm_a": runs_a[0]["meta"]["arm"], "arm_b": runs_b[0]["meta"]["arm"], "seeds": [a["meta"]["seed"] for a, _ in pairs], "tasks": {}}
    spread_ok = len(runs_a) >= 2 and len(runs_b) >= 2
    for task in tasks:
        va = [_task_vectors(a, task) for a, _ in pairs]
        vb = [_task_vectors(b, task) for _, b in pairs]
        for x in va + vb:
            if x["ids"] != va[0]["ids"]:
                raise SystemExit(f"{task}: rozne przyklady miedzy przebiegami (inne dane lub limit); porownanie parowane niemozliwe")
        n = len(va[0]["ids"])
        per_seed = []
        for (ra_, rb_), xa, xb in zip(pairs, va, vb):
            b_only = sum(1 for p, q in zip(xa["acc"], xb["acc"]) if p and not q)
            c_only = sum(1 for p, q in zip(xa["acc"], xb["acc"]) if q and not p)
            per_seed.append({"seed": ra_["meta"]["seed"], "A": {m: xa["summary"][m] for m in METRICS}, "B": {m: xb["summary"][m] for m in METRICS},
                             "mcnemar_only_A": b_only, "mcnemar_only_B": c_only, "mcnemar_p": mcnemar_exact(b_only, c_only)})
        out_metrics = {}
        for m in METRICS:
            a_vals = {r["meta"]["seed"]: r["tasks"][task]["summary"][m] for r in runs_a}
            b_vals = {r["meta"]["seed"]: r["tasks"][task]["summary"][m] for r in runs_b}
            diffs_seed = [ps["A"][m] - ps["B"][m] for ps in per_seed]
            delta = sum(diffs_seed) / len(diffs_seed)
            spread = max(max(a_vals.values()) - min(a_vals.values()), max(b_vals.values()) - min(b_vals.values())) if spread_ok else None
            if m == "bpb_odp":
                nbytes = va[0]["bytes"]
                dbits = [sum(xa["bits"][i] - xb["bits"][i] for xa, xb in zip(va, vb)) / len(va) for i in range(n)]
                pt, lo, hi = paired_bootstrap_ratio(dbits, nbytes, n_boot)
            else:
                dd = [sum(xa[m][i] - xb[m][i] for xa, xb in zip(va, vb)) / len(va) for i in range(n)]  # acc, acc_byte, ce_choice
                pt, lo, hi = paired_bootstrap_mean(dd, n_boot)
            signs = [(d > 0) - (d < 0) for d in diffs_seed]
            out_metrics[m] = {"mean_A": sum(ps["A"][m] for ps in per_seed) / len(per_seed), "mean_B": sum(ps["B"][m] for ps in per_seed) / len(per_seed),
                              "delta": delta, "seed_spread": spread, "ci95": [lo, hi], "verdict": verdict(m, delta, spread, signs, (lo, hi))}
        t0 = pairs[0][0]["tasks"][task]
        res["tasks"][task] = {"n": n, "chance": t0["summary"]["chance"], "per_seed": per_seed, "pooled": out_metrics}
    return res


def format_compare(res: dict) -> str:
    A, B = res["arm_a"], res["arm_b"]
    L = [f"# Porownanie A={A} vs B={B}  (ziarna: {res['seeds']}; delta = A - B; dla bpb_odp nizej = lepiej)",
         "Regula: |delta| < rozrzut miedzy ziarnami = BRAK ROZNICY (patrz docstring model_ab/bench_tasks.py).", ""]
    L.append("| zadanie | n | los | metryka | A | B | delta | rozrzut ziaren | CI95 delta | werdykt |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for task, t in res["tasks"].items():
        for m, v in t["pooled"].items():
            sp = "-" if v["seed_spread"] is None else f"{v['seed_spread']:.4f}"
            L.append(f"| {task} | {t['n']} | {t['chance']:.2f} | {m} | {v['mean_A']:.4f} | {v['mean_B']:.4f} | {v['delta']:+.4f} | {sp} | "
                     f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['verdict']} |")
    L += ["", "## Per ziarno (acc, bpb_odp, McNemar na tych samych przykladach)", "", f"| zadanie | ziarno | acc {A} | acc {B} | bpb {A} | bpb {B} | tylko {A} | tylko {B} | p McNemara |", "|---|---|---|---|---|---|---|---|---|"]
    for task, t in res["tasks"].items():
        for ps in t["per_seed"]:
            L.append(f"| {task} | {ps['seed']} | {ps['A']['acc']:.4f} | {ps['B']['acc']:.4f} | {ps['A']['bpb_odp']:.4f} | {ps['B']['bpb_odp']:.4f} | "
                     f"{ps['mcnemar_only_A']} | {ps['mcnemar_only_B']} | {ps['mcnemar_p']:.3f} |")
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------------------------------
# dane i tokenizacja
# ---------------------------------------------------------------------------------------------------------------------
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_data(data_dir: Path, tasks: list[str] | None, limit: int) -> tuple[dict, dict]:
    man = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    out = {}
    for name, info in man["tasks"].items():
        if tasks and name not in tasks:
            continue
        p = data_dir / info["jsonl"]
        if sha256_file(p) != info["sha256"]:
            raise SystemExit(f"{p}: suma sha256 nie zgadza sie z manifestem (inne dane niz przy przygotowaniu)")
        ex = [json.loads(x) for x in p.read_text(encoding="utf-8").split("\n") if x.strip()]
        out[name] = {"info": info, "examples": ex[:limit] if limit else ex}
    missing = set(tasks or []) - set(out)
    if missing:
        raise SystemExit(f"brak zadan w {data_dir}: {sorted(missing)}")
    return out, man


class Tok:
    """Tokenizer HF z kodowaniem napisow laczonych (kontekst + odpowiedz) i offsetami w znakach."""

    def __init__(self, path: str):
        from tokenizers import Tokenizer
        self.path = path
        self.sha = sha256_file(Path(path))
        self.tk = Tokenizer.from_file(path)
        self.bos = self.tk.token_to_id("<|bos|>")
        if self.bos is None:
            raise SystemExit(f"{path}: tokenizer nie ma <|bos|>")
        self.vocab = self.tk.get_vocab_size(with_added_tokens=True)
        self.added = set(self.tk.get_added_tokens_decoder().keys())

    def encode(self, texts: list[str]) -> list[tuple[list[int], list[tuple[int, int]]]]:
        encs = self.tk.encode_batch(texts, add_special_tokens=False)
        return [(e.ids, [tuple(o) for o in e.offsets]) for e in encs]


def prepare_task_tokens(tok: Tok, examples: list[dict]) -> list[dict]:
    """Per przyklad: C (kontekst osobno) i F_i (kontekst+odpowiedz_i) z offsetami. Zwraca liste slownikow."""
    texts = []
    for e in examples:
        texts.append(e["ctx"])
        texts += [e["ctx"] + c for c in e["choices"]]
    enc = tok.encode(texts)
    out, k = [], 0
    for e in examples:
        c_ids, _ = enc[k]
        fs = enc[k + 1: k + 1 + len(e["choices"])]
        k += 1 + len(e["choices"])
        out.append({"c": c_ids, "f": [f[0] for f in fs], "off": [f[1] for f in fs], "boundary": len(e["ctx"])})
    return out


def truncate(tk_ex: dict, ctx: int) -> tuple[dict, bool]:
    """Obciecie z lewej, gdy najdluzsza F > ctx (BOS dochodzi osobno, wiec wejscie modelu = len(F) tokenow)."""
    t = max(0, max(len(f) for f in tk_ex["f"]) - ctx)
    if t == 0:
        return tk_ex, False
    if t >= len(tk_ex["c"]):
        raise SystemExit("odpowiedz dluzsza niz okno modelu; zmniejsz --max-bytes przy przygotowaniu danych")
    return {"c": tk_ex["c"][t:], "f": [f[t:] for f in tk_ex["f"]], "off": [o[t:] for o in tk_ex["off"]], "boundary": tk_ex["boundary"]}, True


# ---------------------------------------------------------------------------------------------------------------------
# model i punktowanie (tu torch)
# ---------------------------------------------------------------------------------------------------------------------
def pick_device(arg: str) -> str:
    import torch
    if arg != "auto":
        return arg
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(ckpt: str, device: str):
    import torch
    from .model import LM, Config
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    cfg = Config(**{k: v for k, v in ck["config"].items() if k in Config.__dataclass_fields__})
    model = LM(cfg)
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    return model.to(device).eval(), cfg


def seq_logprobs(model, seqs: list[list[int]], bos: int, device: str, amp, max_batch_tokens: int):
    """Dla kazdej sekwencji ids: (lp[j] = log P(ids[j] | BOS, ids[:j]), ok[j] = argmax == ids[j]). Kolejnosc wejscia zachowana."""
    import numpy as np
    import torch
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    lps: list = [None] * len(seqs)
    oks: list = [None] * len(seqs)
    emb = model.emb.weight
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * len(seqs[order[j]]) <= max_batch_tokens:
            j += 1
        idx = order[i:j]
        L = max(len(seqs[k]) for k in idx)
        x = torch.zeros(len(idx), L, dtype=torch.long)
        y = torch.zeros(len(idx), L, dtype=torch.long)
        for r, k in enumerate(idx):
            s = seqs[k]
            x[r, 0] = bos
            x[r, 1:len(s)] = torch.tensor(s[:-1], dtype=torch.long)
            y[r, :len(s)] = torch.tensor(s, dtype=torch.long)
        x, y = x.to(device), y.to(device)
        with torch.no_grad():
            if amp is not None:
                with torch.autocast(device_type=device.split(":")[0], dtype=amp):
                    h = model.hidden(x)
            else:
                h = model.hidden(x)
            hf = h.reshape(-1, h.shape[-1])
            yf = y.reshape(-1)
            lp = torch.empty(yf.shape[0], dtype=torch.float32, device=device)
            ok = torch.empty(yf.shape[0], dtype=torch.bool, device=device)
            for a in range(0, yf.shape[0], 4096):
                logits = (hf[a:a + 4096] @ emb.t()).float()
                lse = torch.logsumexp(logits, dim=-1)
                tgt = logits.gather(1, yf[a:a + 4096, None])[:, 0]
                lp[a:a + 4096] = tgt - lse
                ok[a:a + 4096] = logits.argmax(-1) == yf[a:a + 4096]
        lp = lp.view(len(idx), L).cpu().numpy()
        ok = ok.view(len(idx), L).cpu().numpy()
        for r, k in enumerate(idx):
            n = len(seqs[k])
            lps[k] = lp[r, :n].astype(np.float64)
            oks[k] = ok[r, :n]
        i = j
    return lps, oks


def run_model(label: str, ckpt: str, tok: Tok, data: dict, device: str, dtype: str, batch_tokens: int, tok_cache: dict) -> dict:
    import torch
    t0 = time.time()
    model, cfg = load_model(ckpt, device)
    if cfg.vocab != tok.vocab:
        raise SystemExit(f"{ckpt}: vocab modelu {cfg.vocab} != vocab tokenizera {tok.vocab} ({tok.path})")
    amp = torch.bfloat16 if (dtype == "bf16" and device.startswith("cuda")) else None
    res_tasks, n_trunc, n_special = {}, 0, 0
    for name, d in data.items():
        key = (tok.sha, name, len(d["examples"]))
        if key not in tok_cache:
            tok_cache[key] = prepare_task_tokens(tok, d["examples"])
        tks = []
        for t in tok_cache[key]:
            t2, tr = truncate(t, cfg.ctx)
            n_trunc += tr
            tks.append(t2)
        n_special += sum(1 for t in tks for f in t["f"] if any(i in tok.added for i in f))
        seqs = []
        for t in tks:
            seqs.append(t["c"])
            seqs += t["f"]
        lps, oks = seq_logprobs(model, seqs, tok.bos, device, amp, batch_tokens)
        exs, k = [], 0
        for ex, t in zip(d["examples"], tks):
            c_lp = lps[k].tolist()
            nc = len(ex["choices"])
            cand = []
            for q in range(nc):
                f_lp = lps[k + 1 + q].tolist()
                cand.append(score_candidate(t["f"][q], t["c"], f_lp, c_lp, oks[k + 1 + q].tolist(), t["off"][q], t["boundary"]))
            k += 1 + nc
            rec = {"id": ex["id"], "label": ex["label"], "lp": [round(c["lp"], 5) for c in cand], "lpo": [round(c["lp_off"], 5) for c in cand],
                   "nb": [len(c.encode("utf-8")) for c in ex["choices"]], "nt": [c["nt"] for c in cand],
                   "st": [int(c["straddle"]) for c in cand], "rt": [int(c["retok"]) for c in cand], "gr": [int(c["greedy"]) for c in cand],
                   "ctx_nats": round(-sum(c_lp), 4), "ctx_bytes": len(ex["ctx"].encode("utf-8"))}
            if ex.get("group"):
                rec["group"] = ex["group"]
            exs.append(rec)
        summ = summarize_task(exs, d["info"]["kind"], d["info"]["chance"])
        res_tasks[name] = {"kind": d["info"]["kind"], "summary": summ, "examples": exs}
        print(f"  {label:24s} {name:18s} n={summ['n']:5d} acc={summ['acc']:.3f} (los {summ['chance']:.2f}) acc_byte={summ['acc_byte']:.3f} "
              f"bpb_odp={summ['bpb_odp']:.3f} straddle={summ['straddle_rate']:.3f}", file=sys.stderr, flush=True)
    meta = {"label": label, "ckpt": str(ckpt), "ckpt_sha256": sha256_file(Path(ckpt)), "tokenizer": tok.path, "tokenizer_sha256": tok.sha,
            "config": cfg.as_dict(), "device": device, "dtype": "bf16" if amp else "fp32", "bench_version": BENCH_VERSION,
            "seconds": round(time.time() - t0, 1), "n_truncated_left": n_trunc, "n_seq_with_added_tokens": n_special,
            "torch": torch.__version__}
    return {"meta": meta, "tasks": res_tasks}


ARM_RE = re.compile(r"^(?P<arm>.+)/s(?P<seed>\d+)$")


def parse_run(spec: str) -> tuple[str, str, str]:
    label, _, rest = spec.partition("=")
    ckpt, _, tokp = rest.partition(",")
    if not label or not ckpt or not tokp:
        raise SystemExit(f"zly --run {spec!r}; oczekiwane etykieta=final.pt,tokenizer.json")
    return label, ckpt, tokp


def discover_runs(root: Path, tok_dir: Path) -> list[tuple[str, str, str]]:
    """Uklad z run_all.sh: ROOT/runs/<ramie>/s<ziarno>/final.pt, tokenizer: tok_dir/<ramie bez -eqsteps>.json."""
    from .arms import base_arm
    out = []
    for p in sorted((root / "runs").glob("*/s*/final.pt")):
        arm, seed = p.parent.parent.name, p.parent.name
        out.append((f"{arm}/{seed}", str(p), str(tok_dir / f"{base_arm(arm)}.json")))
    if not out:
        raise SystemExit(f"nie znaleziono {root}/runs/*/s*/final.pt (trening z --keep-weights?)")
    return out


def cmd_run(a) -> None:
    runs = [parse_run(s) for s in a.run]
    if a.discover:
        runs += discover_runs(Path(a.discover), Path(a.tokenizers))
    if not runs:
        raise SystemExit("podaj --run i/lub --discover")
    labels = [r[0] for r in runs]
    if len(set(labels)) != len(labels):
        raise SystemExit("powtorzone etykiety przebiegow")
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        runs = runs[i::n]
    data, man = load_data(Path(a.data), a.tasks.split(",") if a.tasks else None, a.limit)
    device = pick_device(a.device)
    batch_tokens = a.batch_tokens or (32768 if device.startswith("cuda") else 4096)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man_sha = sha256_file(Path(a.data) / "manifest.json")
    tok_cache: dict = {}
    toks: dict[str, Tok] = {}
    for label, ckpt, tokp in runs:
        m = ARM_RE.match(label)
        arm, seed = (m["arm"], int(m["seed"])) if m else (label, 0)
        fname = out / f"{label.replace('/', '__')}.json"
        if fname.exists() and not a.force:
            print(f"{label}: {fname} istnieje, pomijam (--force nadpisuje)", file=sys.stderr)
            continue
        rj = Path(ckpt).parent / "results.json"
        tok = toks.setdefault(tokp, Tok(tokp))
        if rj.exists():
            want = json.loads(rj.read_text()).get("tokenizer_sha256")
            if want and want != tok.sha:
                raise SystemExit(f"{label}: sha256 tokenizera {tok.sha[:12]} != tokenizer_sha256 z {rj} ({want[:12]}): zla para model/tokenizer")
        print(f"[{label}] {ckpt} + {tokp} na {device}", file=sys.stderr, flush=True)
        res = run_model(label, ckpt, tok, data, device, a.dtype, batch_tokens, tok_cache)
        res["meta"].update({"arm": arm, "seed": seed, "limit": a.limit, "data_dir": str(a.data), "data_manifest_sha256": man_sha,
                            "data_seed": man.get("seed"), "git": _git_sha()})
        tmp = fname.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        tmp.replace(fname)
        print(f"[{label}] zapisano {fname} ({res['meta']['seconds']} s)", file=sys.stderr, flush=True)


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def cmd_compare(a) -> None:
    def load(spec: list[str]) -> list[dict]:
        files: list[Path] = []
        for s in spec:
            p = Path(s)
            files += [p] if p.suffix == ".json" else sorted(Path(a.dir).glob(f"{s.replace('/', '__')}__s*.json"))
        if not files:
            raise SystemExit(f"nie znaleziono wynikow dla {spec} (katalog {a.dir})")
        return [json.loads(f.read_text(encoding="utf-8")) for f in files]

    res = compare_arms(load(a.a), load(a.b), a.tasks.split(",") if a.tasks else None, a.boot)
    txt = format_compare(res)
    print(txt)
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="ocena final.pt na zadaniach")
    r.add_argument("--data", default="artifacts/bench-data")
    r.add_argument("--out", default="artifacts/bench-results")
    r.add_argument("--run", action="append", default=[], help="etykieta=final.pt,tokenizer.json (etykieta ramie/sN dla porownania, np. P42/s1)")
    r.add_argument("--discover", default="", help="ROOT z run_all.sh (ROOT/runs/<ramie>/s<ziarno>/final.pt) razem z --tokenizers")
    r.add_argument("--tokenizers", default="", help="katalog z <ramie>.json (bez -eqsteps) dla --discover")
    r.add_argument("--tasks", default="", help="lista zadan po przecinku (puste = wszystkie z manifestu)")
    r.add_argument("--limit", type=int, default=2000, help="maks. przykladow na zadanie (pierwsze N z losowej kolejnosci zapisanej w jsonl; te same dla wszystkich modeli)")
    r.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32", help="fp32 domyslnie: ta sama precyzja dla wszystkich ramion")
    r.add_argument("--device", default="auto")
    r.add_argument("--batch-tokens", type=int, default=0, help="maks. tokenow w partii (0 = 32768 na cuda, 4096 na cpu)")
    r.add_argument("--shard", default="", help="I/N: ten proces bierze co N-ty przebieg od I (po jednym procesie na karte)")
    r.add_argument("--force", action="store_true")
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser("compare", help="parowane porownanie dwoch ramion")
    c.add_argument("--dir", default="artifacts/bench-results")
    c.add_argument("--a", nargs="+", required=True, help="nazwa ramienia (np. P42) albo pliki JSON")
    c.add_argument("--b", nargs="+", required=True)
    c.add_argument("--tasks", default="")
    c.add_argument("--boot", type=int, default=2000)
    c.add_argument("--json-out", default="")
    c.set_defaults(fn=cmd_compare)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
