"""Szacunek FLOPs i kosztu E-005 z B/tok per domena (artifacts/e004, e003). Czysty Python.

Uruchom: python -m model_ab.estimate [--budget-gb 1.5]   albo   python -m model_ab.estimate --offers oferty.json [--mfu-scale 0.7]
"""

from __future__ import annotations

import argparse

from .budget import MIX, ModelShape, hours_on_gpu, queue_schedule, run_flops, run_tokens, tokens_per_byte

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


MFU = {"H100": 0.25, "A100": 0.30, "RTX 4090": 0.30, "RTX 5090": 0.30, "L40S": 0.30}  # zalozenia dla modelu d=512 (male macierze = nizszy MFU niz 60M), do sprawdzenia w calib
SETUP_H = 1.0   # start instancji i zaleznosci (0,15) + korpus (0,35) + tokenizacja 5 tokenizerow (0,2) + zapas; kalibracja idzie rownolegle na jednej karcie. NIE zmierzone
COMPILE_H = 0.06  # torch.compile + 5 ewaluacji na przebieg (zalozenie)
PACK_H = 0.15   # analiza, ewaluacja z kontekstem w bajtach (rownolegle po kartach), tar, odbior
BUFFER = 1.15
MAIN = ("ours-def64", "ania-tok64k", "slayer-v8", "ours-nosuper64")
DLPERF_ANCHOR = 95.0  # dlperf/GPU oferty A100 (model M2: przepustowosc proporcjonalna do dlperf Vast, kotwica = czas A100 z modelu M1)


def gpu_key(name: str) -> str:
    n = name.upper().replace("_", " ")
    for k in ("H100 SXM", "H100 NVL", "H100 PCIE", "L40S", "RTX 4090", "RTX 5090"):
        if k in n:
            return k if k != "H100 PCIE" else "H100 PCIe"
    if "A100" in n:
        return "A100"
    raise KeyError(name)


def load_offers(paths: list[str]) -> list[dict]:
    """Surowe odczyty `vastai search offers --raw` (lista) albo plik z kluczem `offers`; duplikaty po id usuniete."""
    import json

    seen: dict[int, dict] = {}
    for p in paths:
        d = json.loads(open(p).read())
        for o in d["offers"] if isinstance(d, dict) else d:
            seen[o["id"]] = o
    return list(seen.values())


def eligible(o: dict) -> bool:
    return (o["reliability2"] >= 0.98 and o["disk_space"] >= 150 and o["inet_down"] >= 500 and o["cuda_max_good"] >= 12.8
            and not o["geolocation"].endswith("CN") and o.get("verified", True) is not False)


def plan(o: dict, budget: float, seeds: int, mfu_scale: float, model: str = "M1") -> dict:
    """Czas zegarowy i koszt calosci jednej oferty: jeden przebieg na karte, kolejka 12 przebiegow + 128k na koncu."""
    n, k = o["num_gpus"], gpu_key(o["gpu_name"])
    mfu = MFU[k.split()[0] if k.startswith("H100") else k] * mfu_scale

    def run_h(name: str, vocab: int) -> float:
        f = run_flops(ModelShape(vocab=vocab), budget, BPT[name])
        if model == "M1":
            return hours_on_gpu(f, PEAK[k], mfu) + COMPILE_H
        return hours_on_gpu(f, PEAK["A100"], MFU["A100"] * mfu_scale) * DLPERF_ANCHOR / (o["dlperf"] / n) + COMPILE_H

    main = [run_h(t, 65536) for _ in range(seeds) for t in MAIN]
    extra = [run_h("ours-def128", 131072) for _ in range(seeds)]
    import math

    pilot = math.ceil(6 / n) * (0.25 * (sum(main) / len(main)) + COMPILE_H) if n >= 3 else 0.0   # 6 zadan pilota (2 tokenizery x 3 LR) w ceil(6/n) falach, po 1/4 przebiegu; przy n < 3 bez pilota (LR 1e-3)
    q_main, _ = queue_schedule(main, n)
    q_all, _ = queue_schedule(main + extra, n)
    price = o["dph_total"]
    out = {}
    for tag, q in (("bez128", q_main), ("z128", q_all)):
        wall = SETUP_H + pilot + q + PACK_H
        out[tag] = {"wall_h": wall, "cost": price * wall * BUFFER}
    out.update(price=price, n=n, gpu=k, pilot_h=pilot, run_h=sum(main) / len(main), util_main=sum(main) / (n * q_main))
    return out


def offers_table(paths: list[str], budget: float, seeds: int, mfu_scale: float = 1.0, top: int = 14, min_gpus: int = 1, sort: str = "cost") -> None:
    offers = [o for o in load_offers(paths) if eligible(o) and o["num_gpus"] >= min_gpus]
    rows = []
    for o in offers:
        m1, m2 = plan(o, budget, seeds, mfu_scale, "M1"), plan(o, budget, seeds, mfu_scale, "M2")
        pess = plan(o, budget, seeds, mfu_scale * 0.7, "M1")
        rows.append((m1["z128"]["cost"], o, m1, m2, pess))
    rows.sort(key=(lambda r: r[0]) if sort == "cost" else (lambda r: (r[2]["z128"]["wall_h"], r[0])))
    print("| oferta (GPU x n, id, region) | $/h (dysk 80 GB) | niezaw. | siec Mb/s | CPU rdz./RAM GB | wall z 128k (h) M1 / M2 | koszt calosci z 128k M1 / M2 (bufor 15%) | pesymistycznie (MFU x0,7) | koszt bez 128k M1 | wykorz. kart (4x3) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, o, m1, m2, pess in rows[:top]:
        print(f"| {m1['gpu']} x{m1['n']}, {o['id']}, {o['geolocation']} | {m1['price']:.2f} | {o['reliability2']:.3f} | {o['inet_down']:.0f} | "
              f"{o['cpu_cores_effective']:.0f} / {o['cpu_ram'] / 1000:.0f} | {m1['z128']['wall_h']:.1f} / {m2['z128']['wall_h']:.1f} | "
              f"**${m1['z128']['cost']:.1f}** / ${m2['z128']['cost']:.1f} | ${pess['z128']['cost']:.1f} | ${m1['bez128']['cost']:.1f} | {m1['util_main']:.0%} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offers", nargs="+", help="JSON-y z ofertami vast (odczyt --raw, bez klucza) -> tabela kosztu calosci")
    ap.add_argument("--mfu-scale", type=float, default=1.0, help="mnoznik MFU (0.7 = wariant pesymistyczny)")
    ap.add_argument("--budget-gb", type=float, default=1.5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--min-gpus", type=int, default=1)
    ap.add_argument("--top", type=int, default=14)
    ap.add_argument("--sort", choices=("cost", "wall"), default="cost")
    a = ap.parse_args()
    budget = a.budget_gb * 1e9
    if a.offers:
        offers_table(a.offers, budget, a.seeds, a.mfu_scale, a.top, a.min_gpus, a.sort)
        return
    base = ModelShape()
    print(f"cialo {base.body_params() / 1e6:.1f}M, embeddingi 64k {base.embed_params() / 1e6:.1f}M, razem {base.total_params() / 1e6:.1f}M; "
          f"128k: embeddingi {ModelShape(vocab=131072).embed_params() / 1e6:.1f}M, razem {ModelShape(vocab=131072).total_params() / 1e6:.1f}M")
    print(f"embeddingi / razem: 64k {base.embed_params() / base.total_params():.1%}, 128k {ModelShape(vocab=131072).embed_params() / ModelShape(vocab=131072).total_params():.1%}")
    print(f"FLOPs/token (trening): 6 x razem = {6 * base.total_params() / 1e6:.0f}M, 6 x cialo = {6 * base.body_params() / 1e6:.0f}M, "
          f"uwaga (12 L d ctx) = {12 * base.n_layers * base.d_model * base.ctx / 1e6:.0f}M; 128k/64k FLOPs na token = "
          f"{ModelShape(vocab=131072).train_flops_per_token() / base.train_flops_per_token():.2f}\n")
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
