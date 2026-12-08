"""Analiza wynikow E-005: rownosc bajtow, BPB per domena (srednia i rozrzut po ziarnach), kontrasty zarejestrowane.

Uklad wejscia: <results>/<tokenizer>/s<ziarno>/{results.json,per_doc.jsonl}; `--results` mozna podac wiele razy (np. E-007 + ponowne uzycie
przebiegow E-005, z `--include` i `--rename stara=nowa`). Przebiegi `X-eqsteps` (kontrola rownych krokow, results.json["control"]) sa raportowane
osobno od rownych bajtow i NIE wchodza do kontroli rownosci bajtow; zamiast niej sprawdzamy, ze maja tyle krokow co partner.
Ponowne uzycie cudzych przebiegow wymaga identycznej receptury (config modelu, LR, kroki na krok, harmonogram) i tych samych shardow: sprawdza to `check_recipe`.
Kontrasty (rejestrowane PRZED danymi): trzy glowne (CONTRASTS) + informacyjne. Reguła: roznica jest
"rzeczywista" tylko gdy (i) przedzial 95% z sparowanego bootstrapu po dokumentach (te same losowania dla
obu modeli, wszystkie ziarna razem) nie obejmuje 0 ORAZ (ii) roznica ma ten sam znak w KAZDYM ziarnie.
Inaczej "szum". Przy 3 ziarnach rozrzut miedzy ziarnami to tylko przyblizenie.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DOMAINS = ("pl", "en", "code", "math", "agent")  # kolejnosc raportu: domeny polskie najpierw
DOMAIN_LABEL = {"pl": "PL", "en": "EN", "code": "kod", "math": "math", "agent": "agent"}
RECIPE_ARGS = ("lr", "warmup_frac", "final_lr_frac", "weight_decay", "grad_clip", "tokens_per_step", "ctx", "d_model", "n_layers", "n_heads",
               "d_ff", "max_shards", "eval_stride", "eval_bytes_final")
PROFILE = {"pl": 25.0, "en": 25.0, "code": 25.0, "math": 25.0}
PRACTICAL_PCT = 0.5  # prog istotnosci praktycznej: % wazonego BPB (propozycja do zamrozenia)
CONTRASTS_PRIMARY = [("ours-def64", "ania-tok64k"), ("ours-def64", "slayer-v8"), ("ours-def64", "ours-nosuper64")]
CONTRASTS_INFO = [("ania-tok64k", "slayer-v8"), ("ours-def128", "ours-def64")]


def is_eq(r: dict) -> bool:
    return bool(r.get("control"))


def load(results: Path, include: set[str] | None = None, rename: dict[str, str] | None = None,
         out: dict[str, dict[int, dict]] | None = None) -> dict[str, dict[int, dict]]:
    out = {} if out is None else out
    rename = rename or {}
    for rj in sorted(results.glob("*/s*/results.json")):
        if include is not None and rj.parent.parent.name not in include:
            continue
        r = json.loads(rj.read_text())
        orig = rj.parent.parent.name
        docs: dict[tuple[str, str], tuple[float, int]] = {}
        for line in (rj.parent / "per_doc.jsonl").read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            d = json.loads(line)
            docs[(d["domain"], d["id"])] = (d["bits"], d["bytes"])
        r["_docs"] = docs
        cb = rj.parent / "eval_bytes_ctx.json"
        r["_ctxbytes"] = json.loads(cb.read_text()) if cb.exists() else None
        name = rename.get(orig, orig)
        r["_name"] = name
        if r.get("control") and r["control"].get("partner") in rename:
            r["control"]["partner"] = rename[r["control"]["partner"]]
        if r["seed"] in out.get(name, {}):
            raise SystemExit(f"przebieg {name} ziarno {r['seed']} wystepuje w dwoch katalogach wynikow")
        out.setdefault(name, {})[r["seed"]] = r
    return out


def check_equal_bytes(runs: dict[str, dict[int, dict]]) -> list[str]:
    """Dla kazdego ziarna: identyczna lista (shard, bajty) u wszystkich przebiegow ROWNYCH BAJTOW (bez kontroli rownych krokow)
    i identyczne bajty evalu u WSZYSTKICH (takze kontroli)."""
    problems = []
    seeds = sorted({s for t in runs.values() for s in t})
    for s in seeds:
        shas = {t: r[s]["bytes_consumed_sha256"] for t, r in runs.items() if s in r and not is_eq(r[s])}
        if len(set(shas.values())) > 1:
            problems.append(f"ziarno {s}: rozne listy zuzytych shardow/bajtow: {shas}")
        eb = {t: sum(v["bytes"] for v in r[s]["eval_per_domain"].values()) for t, r in runs.items() if s in r}
        if len(set(eb.values())) > 1:
            problems.append(f"ziarno {s}: rozne bajty evalu: {eb}")
        ref = next((sorted(r[s]["_docs"]) for r in runs.values() if s in r), [])
        bad = [t for t, r in runs.items() if s in r and sorted(r[s]["_docs"]) != ref]
        if bad:
            problems.append(f"ziarno {s}: rozne zbiory dokumentow evalu: {bad}")
    return problems


def check_recipe(runs: dict[str, dict[int, dict]]) -> list[str]:
    """Receptura treningu identyczna u wszystkich przebiegow (warunek ponownego uzycia przebiegow z innego eksperymentu)."""
    problems, ref, ref_name = [], None, ""
    for t, rs in sorted(runs.items()):
        for s, r in sorted(rs.items()):
            sig = {"config": {k: v for k, v in r["config"].items() if k != "vocab"}, **{k: r["args"].get(k) for k in RECIPE_ARGS}}
            if ref is None:
                ref, ref_name = sig, f"{t}/s{s}"
            elif sig != ref:
                diff = sorted(k for k in sig if sig[k] != ref[k])
                problems.append(f"{t}/s{s}: receptura rozna od {ref_name}: {diff}")
    return problems


def check_corpus_manifests(paths: list[str]) -> list[str]:
    """Ponowne uzycie przebiegow z innego eksperymentu: korpus musi byc ten sam tresciowo (sha256 kazdego shardu, rewizje zrodel, ziarno)."""
    ms = [json.loads(Path(p).read_text()) for p in paths]
    sig = [{"seed": m.get("seed"), "revs": m.get("resolved_revisions"), "shards": [(x["id"], x["bytes"], x["sha256"]) for x in m["shards"]],
            "eval": m.get("eval")} for m in ms]
    return [f"manifest korpusu {paths[i]} rozny od {paths[0]}: {sorted(k for k in sig[0] if sig[i][k] != sig[0][k])}"
            for i in range(1, len(sig)) if sig[i] != sig[0]]


def check_eqsteps(runs: dict[str, dict[int, dict]]) -> list[str]:
    """Kontrola rownych krokow: tyle krokow co partner (to samo ziarno) i partner jest w analizie."""
    problems = []
    for t, rs in sorted(runs.items()):
        for s, r in sorted(rs.items()):
            if not is_eq(r):
                continue
            p = r["control"].get("partner")
            if p not in runs or s not in runs[p]:
                problems.append(f"{t}/s{s}: brak partnera {p} w analizie")
            elif r["steps"] != runs[p][s]["steps"]:
                problems.append(f"{t}/s{s}: {r['steps']} krokow, partner {p} ma {runs[p][s]['steps']}")
    return problems


def weighted(per_domain_bpb: dict[str, float]) -> float:
    tot = sum(PROFILE.values())
    return sum(per_domain_bpb[d] * w for d, w in PROFILE.items()) / tot


def contrast(runs, a: str, b: str, n_boot: int = 2000, seed: int = 20261207) -> dict:
    seeds = sorted(set(runs[a]) & set(runs[b]))
    if not seeds:
        return {"a": a, "b": b, "error": "brak wspolnych ziaren"}
    rng = np.random.default_rng(seed)
    per_seed = {}
    # tablice per domena: (ziarno, dokument) -> bity a, bity b, bajty
    dom_arrays = {}
    for dom in PROFILE:
        keys = sorted(k for k in runs[a][seeds[0]]["_docs"] if k[0] == dom)
        by = np.array([runs[a][seeds[0]]["_docs"][k][1] for k in keys], dtype=float)
        A = np.array([[runs[a][s]["_docs"][k][0] for k in keys] for s in seeds])
        Bm = np.array([[runs[b][s]["_docs"][k][0] for k in keys] for s in seeds])
        dom_arrays[dom] = (A, Bm, by)
    for si, s in enumerate(seeds):
        diffs = {d: dom_arrays[d][0][si].sum() / dom_arrays[d][2].sum() - dom_arrays[d][1][si].sum() / dom_arrays[d][2].sum()
                 for d in PROFILE}
        per_seed[s] = {"weighted": weighted(diffs), "domains": diffs}
    point = float(np.mean([v["weighted"] for v in per_seed.values()]))
    boots = np.empty(n_boot)
    dom_boots = {d: np.empty(n_boot) for d in PROFILE}
    for k in range(n_boot):
        dd = {}
        for dom, (A, Bm, by) in dom_arrays.items():
            idx = rng.integers(0, len(by), len(by))
            dd[dom] = float(np.mean((A[:, idx].sum(1) - Bm[:, idx].sum(1)) / by[idx].sum()))
        boots[k] = weighted(dd)
        for dom in PROFILE:
            dom_boots[dom][k] = dd[dom]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    signs = {int(np.sign(v["weighted"])) for v in per_seed.values()}
    real = (lo > 0 or hi < 0) and len(signs) == 1 and 0 not in signs
    ref = float(np.mean([runs[b][s]["weighted_bpb_publiczne_rowne"] for s in seeds]))  # skala: wazone BPB tokenizera b
    rel, rlo, rhi = (100 * point / ref, 100 * float(lo) / ref, 100 * float(hi) / ref)
    if real:
        band = "praktycznie istotne (>= 0,5%)" if abs(rel) >= PRACTICAL_PCT else "mierzalne, ale pomijalne (< 0,5%)"
    else:
        band = "rownowazne (przedzial w +-0,5%)" if max(abs(rlo), abs(rhi)) < PRACTICAL_PCT else "nierozstrzygniete"
    return {"a": a, "b": b, "seeds": seeds, "diff_bpb_a_minus_b": point, "ci95": [float(lo), float(hi)],
            "per_seed": {s: float(v["weighted"]) for s, v in per_seed.items()},
            "per_domain": {d: {"diff": float(np.mean([per_seed[s]["domains"][d] for s in seeds])),
                               "ci95": [float(x) for x in np.percentile(dom_boots[d], [2.5, 97.5])]} for d in PROFILE},
            "rel_pct": rel, "rel_ci95_pct": [rlo, rhi], "practical": band,
            "verdict": ("a lepszy (mniej bitow)" if point < 0 else "b lepszy") if real else "szum"}


def parse_pairs(spec: str) -> list[tuple[str, str]]:
    out = []
    for tok in spec.replace(",", " ").split():
        x, sep, y = tok.partition(":")
        if not sep or not x or not y:
            raise SystemExit(f"zly kontrast {tok!r} (oczekiwane a:b)")
        out.append((x, y))
    return out


def arm_table(runs: dict[str, dict[int, dict]]) -> list[str]:
    """Tabela BPB per domena, domeny polskie najpierw; wiersze wg PL rosnaco; kroki i tokeny trenowane per ramie."""
    head = ["tokenizer", "warunek", "ziarna", "kroki", "tokeny trenowane (M)", "B/tok"] + [DOMAIN_LABEL[d] for d in DOMAINS] + ["wazone"]
    rows = []
    for t, rs in runs.items():
        v = list(rs.values())
        pl = float(np.mean([r["per_domain_bpb"]["pl"] for r in v]))
        cells = []
        for d in DOMAINS:
            x = [r["per_domain_bpb"][d] for r in v]
            cells.append(f"{np.mean(x):.4f} ({max(x) - min(x):.4f})")
        w = [r["weighted_bpb_publiczne_rowne"] for r in v]
        toks = [r.get("tokens_trained", r["steps"] * r["tokens_per_step"]) for r in v]
        bpt = float(np.mean([r["bytes_per_token_train"] for r in v]))
        kind = "rowne kroki" if is_eq(v[0]) else "rowne bajty"
        rows.append((pl, [t, kind, str(len(v)), str(int(np.mean([r["steps"] for r in v]))), f"{np.mean(toks) / 1e6:.1f}", f"{bpt:.3f}"]
                     + cells + [f"{np.mean(w):.4f} ({max(w) - min(w):.4f})"]))
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(r) + " |" for _, r in sorted(rows, key=lambda x: x[0])]
    return lines


def fmt_contrast(c: dict) -> str:
    pl = c["per_domain"]["pl"]
    return (f"{c['a']} vs {c['b']}: {c['diff_bpb_a_minus_b']:+.4f} [{c['ci95'][0]:+.4f}; {c['ci95'][1]:+.4f}], "
            f"({c['rel_pct']:+.2f}% [{c['rel_ci95_pct'][0]:+.2f}; {c['rel_ci95_pct'][1]:+.2f}]), PL {pl['diff']:+.4f} [{pl['ci95'][0]:+.4f}; {pl['ci95'][1]:+.4f}], "
            f"ziarna {c['per_seed']} -> {c['verdict']}; {c['practical']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", action="append", required=True, help="katalog runs/ (wielokrotnie: np. E-007 i przebiegi E-005 do ponownego uzycia)")
    ap.add_argument("--include", default="", help="tylko te nazwy ramion z KAZDEGO katalogu (spacje/przecinki); puste = wszystkie")
    ap.add_argument("--rename", action="append", default=[], help="stara=nowa (np. ours-def64=v0.1-64k); wielokrotnie")
    ap.add_argument("--contrasts", default="", help="kontrasty glowne 'a:b c:d' (a - b); puste = zestaw E-005, jesli ramiona sa obecne")
    ap.add_argument("--corpus-manifest", action="append", default=[],
                    help="corpus/manifest.json eksperymentow, z ktorych pochodza przebiegi (2+ przy ponownym uzyciu): sha256 shardow musza sie zgadzac")
    ap.add_argument("--out-json")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    include = set(a.include.replace(",", " ").split()) or None
    rename = dict(x.split("=", 1) for x in a.rename)
    runs: dict[str, dict[int, dict]] = {}
    for d in a.results:
        load(Path(d), include, rename, runs)
    if not runs:
        raise SystemExit("brak wynikow")
    probs = check_equal_bytes(runs)
    print("## Rownosc bajtow:", "OK" if not probs else "NARUSZENIE")
    for p in probs:
        print(" -", p)
    cprobs = check_corpus_manifests(a.corpus_manifest) if len(a.corpus_manifest) > 1 else []
    if len(a.corpus_manifest) > 1:
        print("## Korpus tresciowo identyczny (sha256 shardow, rewizje, eval):", "OK" if not cprobs else "NARUSZENIE (nie laczyc wynikow!)")
        for p in cprobs:
            print(" -", p)
    rprobs = check_recipe(runs)
    print("## Receptura identyczna u wszystkich przebiegow:", "OK" if not rprobs else "NARUSZENIE (nie porownywac!)")
    for p in rprobs:
        print(" -", p)
    eprobs = check_eqsteps(runs)
    if any(is_eq(r) for rs in runs.values() for r in rs.values()):
        print("## Kontrola rownych krokow (tyle krokow co partner):", "OK" if not eprobs else "NARUSZENIE")
        for p in eprobs:
            print(" -", p)
    print("\n## BPB per domena (srednia po ziarnach i rozstep), domeny polskie najpierw, wiersze wg PL rosnaco; wazone `publiczne-rowne`, agent osobno")
    print("\n".join(arm_table(runs)))
    primary = parse_pairs(a.contrasts) if a.contrasts else CONTRASTS_PRIMARY
    results = []
    sections = [("Kontrasty glowne (zarejestrowane)", primary)]
    if not a.contrasts:
        sections.append(("Kontrasty informacyjne", CONTRASTS_INFO))
    for title, lst in sections:
        print(f"\n## {title}: roznica BPB a - b (ujemna = a lepszy)")
        for x, y in lst:
            if x in runs and y in runs:
                c = contrast(runs, x, y, a.boot)
                results.append(c)
                print("- " + fmt_contrast(c))
            else:
                print(f"- {x} vs {y}: pominiety (brak ramienia w wynikach)")
    for x in sorted(t for t, rs in runs.items() if any(is_eq(r) for r in rs.values())):   # rozklad konfundu krokow
        p = next(iter(runs[x].values()))["control"]["partner"]
        base = x[: -len("-eqsteps")]
        if p not in runs or base not in runs:
            continue
        print(f"\n## Rozklad konfundu krokow: {base} (rowne bajty, wiecej krokow) vs {p}; {x} = {base} z krokami {p}")
        for lab, (u, v) in (("lacznie (rowne bajty)", (base, p)), ("rowne kroki (czysty efekt tokenizera)", (x, p)), ("efekt dodatkowych krokow/danych", (base, x))):
            c = contrast(runs, u, v, a.boot)
            c["label"] = lab
            results.append(c)
            print(f"- {lab}: " + fmt_contrast(c))
    if all(r["_ctxbytes"] for rs in runs.values() for r in rs.values()):
        print("\n## Czulosc: kontekst rowny w bajtach (eval_bytes_ctx.json), wazone BPB: glowny vs rowne bajty")
        for t, rs in sorted(runs.items()):
            m = np.mean([r["weighted_bpb_publiczne_rowne"] for r in rs.values()])
            c = np.mean([r["_ctxbytes"]["weighted_bpb_publiczne_rowne"] for r in rs.values()])
            print(f"- {t}: {m:.4f} -> {c:.4f} (ctx w tokenach {int(np.mean([r['_ctxbytes']['ctx_tokens'] for r in rs.values()]))})")
        order_main = sorted(runs, key=lambda t: np.mean([r["weighted_bpb_publiczne_rowne"] for r in runs[t].values()]))
        order_ctx = sorted(runs, key=lambda t: np.mean([r["_ctxbytes"]["weighted_bpb_publiczne_rowne"] for r in runs[t].values()]))
        print("kolejnosc glowna:", order_main, "| rowne bajty:", order_ctx, "| zgodna:", order_main == order_ctx)
    else:
        print("\n(czulosc kontekstu w bajtach: brak eval_bytes_ctx.json - jeszcze nie wykonana)")
    if a.out_json:
        Path(a.out_json).write_text(json.dumps({"equal_bytes_problems": probs, "recipe_problems": rprobs, "corpus_problems": cprobs, "eqsteps_problems": eprobs,
                                                "contrasts": results}, indent=1))


if __name__ == "__main__":
    main()
