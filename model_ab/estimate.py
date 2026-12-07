"""Szacunek FLOPs i kosztu E-005 z B/tok per domena (artifacts/e004, e003). Czysty Python.

Uruchom: python -m model_ab.estimate [--budget-gb 3]
"""

from __future__ import annotations

import argparse

from .budget import MIX, ModelShape, hours_on_gpu, run_flops, run_tokens, tokens_per_byte

# B/tok per domena, zmierzone 2026-12-07 na zestawach testowych repo (pierwsze 600 dok. PL, 1500 EN/kod/math, 706 agent_dev).
BPT = {
    "ours-def64": {"pl": 4.288, "en": 5.309, "code": 4.206, "math": 3.779, "agent": 4.834},
    "ours-nosuper64": {"pl": 3.932, "en": 4.473, "code": 3.645, "math": 3.233, "agent": 3.662},
    "ania-tok64k": {"pl": 4.321, "en": 5.168, "code": 3.918, "math": 3.750, "agent": 4.174},
    "slayer-v8": {"pl": 4.289, "en": 5.158, "code": 3.980, "math": 3.822, "agent": 4.351},
    "ours-def128": {"pl": 4.717, "en": 5.828, "code": 4.518, "math": 4.038, "agent": 5.147},
}
VOCAB = {"ours-def128": 131072}
# szczytowe TFLOPS bf16 (dense, akumulacja fp32), dane producentow z pamieci - zalozenie do sprawdzenia
PEAK = {"H100 SXM": 989, "H100 NVL": 835, "H100 PCIe": 756, "A100": 312, "RTX 4090": 165, "RTX 5090": 210, "L40S": 362}


MFU = {"H100": 0.28, "A100": 0.35, "RTX 4090": 0.35, "RTX 5090": 0.35, "L40S": 0.35}  # zalozenia, patrz docs/e005-plan-modele.md
SETUP_H = 1.5  # pobranie i czyszczenie danych, tokenizacja 4 tokenizerow, kompilacja, ewaluacje; liczone po cenie instancji


def gpu_key(name: str) -> str:
    return {"H100_SXM": "H100 SXM", "H100_NVL": "H100 NVL", "H100_PCIE": "H100 PCIe", "A100_SXM4": "A100", "A100_PCIE": "A100",
            "RTX_4090": "RTX 4090", "RTX_5090": "RTX 5090", "L40S": "L40S"}[name]


def makespan(run_hours: list[float], n: int) -> float:
    """Niezalezne przebiegi, jeden na GPU, zachlanne szeregowanie od najdluzszego (LPT)."""
    load = [0.0] * n
    for h in sorted(run_hours, reverse=True):
        i = load.index(min(load))
        load[i] += h
    return max(load)


DLPERF_ANCHOR = 95.0  # dlperf/GPU oferty A100 (model M2: przepustowosc proporcjonalna do dlperf Vast, kotwica = czas A100 z modelu M1)


def offers_table(path: str, budget: float, seeds: int, mfu_scale: float = 1.0, disk_gb: int = 200) -> None:
    import json

    data = json.loads(open(path).read())
    base = ModelShape()
    flops = [run_flops(base, budget, BPT[n]) for n in ("ours-def64", "ania-tok64k", "slayer-v8", "ours-nosuper64") for _ in range(seeds)]
    print(f"Odczyt: {data['read_at']}; filtry: {data['filters']}")
    print("| GPU x n | oferta | $/h (+dysk) | niezaw. | siec down Mb/s | CUDA | czas przebiegow (h) M1 / M2 | + start (h) | wall (h) M1 / M2 | koszt calosci M1 / M2 | 128k dodatkowo |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in data["rows"]:
        k = gpu_key(r["gpu"])
        mfu = MFU[k.split()[0] if k.startswith("H100") else k] * mfu_scale
        hrs = [hours_on_gpu(f, PEAK[k], mfu) for f in flops]
        # M2: czas jak A100 (M1, MFU 0,35), skalowany dlperf/GPU oferty wzgledem kotwicy
        hrs2 = [hours_on_gpu(f, PEAK["A100"], MFU["A100"] * mfu_scale) * DLPERF_ANCHOR / (r["dlperf"] / r["n"]) for f in flops]
        span2 = makespan(hrs2, r["n"])
        span = makespan(hrs, r["n"])
        price = r["dph_total"] + disk_gb * r["storage"] / 730.0
        wall = span + SETUP_H
        h128 = hours_on_gpu(run_flops(ModelShape(vocab=131072), budget, BPT["ours-def128"]), PEAK[k], mfu) * seeds / r["n"]
        print(f"| {k} x{r['n']} | {r['id']} {r['geo']} | {price:.2f} | {r['rel']:.3f} | {r['down']:.0f} | {r['cuda']} | {span:.1f} / {span2:.1f} | {SETUP_H} | {wall:.1f} / {span2 + SETUP_H:.1f} | ${price * wall:.1f} / ${price * (span2 + SETUP_H):.1f} | +${price * h128:.1f} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offers", help="JSON z ofertami vast (odczyt, bez klucza) -> tabela kosztu calosci")
    ap.add_argument("--mfu-scale", type=float, default=1.0, help="mnoznik MFU (0.7 = wariant pesymistyczny)")
    ap.add_argument("--budget-gb", type=float, default=3.0)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    budget = a.budget_gb * 1e9
    if a.offers:
        offers_table(a.offers, budget, a.seeds, a.mfu_scale)
        return
    base = ModelShape()
    print(f"cialo {base.body_params() / 1e6:.1f}M, embeddingi 64k {base.embed_params() / 1e6:.1f}M, razem {base.total_params() / 1e6:.1f}M; "
          f"128k: embeddingi {ModelShape(vocab=131072).embed_params() / 1e6:.1f}M, razem {ModelShape(vocab=131072).total_params() / 1e6:.1f}M")
    print(f"FLOPs/token (trening): 6 x razem = {6 * base.total_params() / 1e6:.0f}M, 6 x cialo = {6 * base.body_params() / 1e6:.0f}M, "
          f"uwaga (12 L d ctx) = {12 * base.n_layers * base.d_model * base.ctx / 1e6:.0f}M\n")
    print("| tokenizer | B/tok mieszanki | tokeny (mld) | kroki (131k tok) | FLOPs/przebieg (6N razem + uwaga) | 6 x N_cialo x tok | 6 x N_razem x tok |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    tot = {"all": 0.0}
    runs = {}
    for name, bpt in BPT.items():
        sh = ModelShape(vocab=VOCAB.get(name, 65536))
        tok = run_tokens(budget, bpt)
        f_full = run_flops(sh, budget, bpt)
        f_body = 6 * sh.body_params() * tok
        f_tot = 6 * sh.total_params() * tok
        runs[name] = f_full
        print(f"| {name} | {1 / tokens_per_byte(bpt):.3f} | {tok / 1e9:.3f} | {tok / 131072:,.0f} | {f_full:.3e} | {f_body:.3e} | {f_tot:.3e} |")
    four = ["ours-def64", "ania-tok64k", "slayer-v8", "ours-nosuper64"]
    matrix = sum(runs[n] for n in four) * a.seeds
    print(f"\nMacierz 4 tokenizery x {a.seeds} ziarna: {matrix:.3e} FLOPs; z ramieniem 128k (x{a.seeds}): {matrix + runs['ours-def128'] * a.seeds:.3e}")
    print("\nGodziny GPU dla macierzy 4x3 (bez 128k) przy MFU 30% / 40%:")
    for g, tf in PEAK.items():
        print(f"- {g}: {hours_on_gpu(matrix, tf, 0.30):.1f} h / {hours_on_gpu(matrix, tf, 0.40):.1f} h")


if __name__ == "__main__":
    main()
