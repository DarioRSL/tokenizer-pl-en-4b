"""Lekcja 2: ile B/tok daje podwojenie slownika i jak to zalezy od probki treningowej.

Dla jednego katalogu z probka treningowa (pliki *.txt) skrypt:
  1. trenuje tokenizery 64k i 128k (opcjonalnie 100k) - jak w E-001: o200k, bez normalizacji,
  2. liczy `tokenizer-eval` na 7 zestawach testowych z data/raw/test/*.jsonl,
  3. wypisuje B/tok per zestaw i przyrost 64k->128k w % (tokeny przy 64k / tokeny przy 128k - 1),
     osobno dla PL razem, EN, kodu, matematyki i dla mieszanki 35/33/25/7 (jak w E-001).

Uzycie (z katalogu repo):
    uv run python lekcje/02_krzywa.py --train-dir data/raw/train-1-300 --out artifacts/lekcja02/probka1-300
    uv run python lekcje/02_krzywa.py --train-dir data/raw/train-2-1000 --out artifacts/lekcja02/probka2-1000 --with-100k
Gotowe tokenizery w --out sa ponownie uzywane (dodaj --retrain, zeby trenowac od nowa).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

TESTS = ["pl_finepdfs_edu", "pl_fineweb2_late", "pl_wolne_lektury", "pl_dziennik_ustaw",
         "en_fineweb_edu", "math_finemath", "code_python"]
PL = TESTS[:4]
MIX = {"PL": 35, "EN": 33, "kod": 25, "mat": 7}  # bajtowe udzialy probki z pilota (nie wagi docelowe modelu)


def run(cmd: list[str], log: Path | None = None) -> None:
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True)
    if log:
        log.write_text(res.stdout + res.stderr, encoding="utf-8")
    if res.returncode:
        sys.exit(f"Blad polecenia {' '.join(cmd[:4])}...:\n{res.stderr[-1500:]}")
    print(f"  ok ({time.time() - t0:.0f} s)", flush=True)


def bpt_groups(per_file: dict) -> dict[str, tuple[int, int]]:
    """(bajty, tokeny) per grupa: PL razem (suma po czterech zestawach), EN, kod, math."""
    def pair(names):
        return (sum(per_file[n]["bytes"] for n in names), sum(per_file[n]["tokens_nfc"] for n in names))
    return {"PL": pair(PL), "EN": pair(["en_fineweb_edu"]), "kod": pair(["code_python"]),
            "mat": pair(["math_finemath"])}


def mixture_bpt(groups: dict[str, tuple[int, int]]) -> float:
    """Wazona srednia harmoniczna B/tok: 1 / sum(w / bpt). To samo co w E-001."""
    return 1.0 / sum((MIX[g] / 100) / (b / t) for g, (b, t) in groups.items())


def summarize(ev: dict, small: str, big: str) -> dict:
    """Tabela wynikow: per zestaw i grupa B/tok dla obu rozmiarow oraz przyrost big wzgledem small."""
    rows = {}
    for name in TESTS:
        a, b = ev[small]["per_file"][name], ev[big]["per_file"][name]
        rows[name] = {"bpt_small": a["bytes_per_token"], "bpt_big": b["bytes_per_token"],
                      "growth_pct": (a["tokens_nfc"] / b["tokens_nfc"] - 1) * 100}
    ga, gb = bpt_groups(ev[small]["per_file"]), bpt_groups(ev[big]["per_file"])
    for g in ga:
        rows[g] = {"bpt_small": ga[g][0] / ga[g][1], "bpt_big": gb[g][0] / gb[g][1],
                   "growth_pct": (ga[g][1] / gb[g][1] - 1) * 100}
    ma, mb = mixture_bpt(ga), mixture_bpt(gb)
    rows["mieszanka 35/33/25/7"] = {"bpt_small": ma, "bpt_big": mb, "growth_pct": (mb / ma - 1) * 100}
    return rows


def print_table(rows: dict, small: str, big: str) -> None:
    print(f"\n{'zestaw':<24}{'B/tok ' + small:>16}{'B/tok ' + big:>16}{'przyrost %':>12}")
    for name, r in rows.items():
        sep = "\n" if name in ("PL",) else ""
        print(f"{sep}{name:<24}{r['bpt_small']:>16.3f}{r['bpt_big']:>16.3f}{r['growth_pct']:>+12.2f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-dir", type=Path, required=True, help="katalog z *.txt probki treningowej")
    ap.add_argument("--out", type=Path, required=True, help="gdzie zapisac tokenizery i wyniki")
    ap.add_argument("--test-dir", type=Path, default=Path("data/raw/test"))
    ap.add_argument("--with-100k", action="store_true", help="dodatkowo slownik 100k")
    ap.add_argument("--retrain", action="store_true", help="trenuj od nowa, nawet gdy tokenizery sa gotowe")
    args = ap.parse_args()

    files = sorted(args.train_dir.glob("*.txt"))
    if not files:
        sys.exit(f"Brak plikow *.txt w {args.train_dir}")
    sizes = {64: 64000, 128: 128000} | ({100: 100000} if args.with_100k else {})
    args.out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    print(f"Probka: {args.train_dir} ({sum(f.stat().st_size for f in files) / 1e6:.0f} MB, {len(files)} plikow)")

    for k, v in sorted(sizes.items()):
        tok_dir = args.out / f"tok-{k}k"
        if (tok_dir / "tokenizer.json").is_file() and not args.retrain:
            print(f"[trening {k}k] gotowy, pomijam")
            continue
        print(f"[trening {k}k] V={v}", flush=True)
        run([sys.executable, "-m", "tokenizer_lab.train", "--input", *map(str, files), "--vocab-size", str(v),
             "--pretokenizer", "o200k", "--output", str(tok_dir)], args.out / f"train-{k}k.log")

    print("[ewaluacja] 7 zestawow testowych", flush=True)
    ev_json = args.out / "eval.json"
    run([sys.executable, "-m", "tokenizer_lab.evaluate", "--tokenizer",
         *[str(args.out / f"tok-{k}k" / "tokenizer.json") for k in sorted(sizes)],
         "--test", *[str(args.test_dir / f"{n}.jsonl") for n in TESTS],
         "--json-out", str(ev_json)], args.out / "eval.md")
    ev = json.loads(ev_json.read_text(encoding="utf-8"))

    summary = {"train_dir": str(args.train_dir), "vocabs": sorted(sizes.values()), "wall_seconds": None, "growth": {}}
    pairs = [("tok-64k", "tok-128k")] + ([("tok-64k", "tok-100k"), ("tok-100k", "tok-128k")] if args.with_100k else [])
    for a, b in pairs:
        rows = summarize(ev, a, b)
        print(f"\n=== Przyrost B/tok {a} -> {b} (probka {args.train_dir.name}) ===")
        print_table(rows, a, b)
        summary["growth"][f"{a}->{b}"] = rows
    summary["wall_seconds"] = round(time.time() - t_start)
    (args.out / "wynik.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nZapisano {args.out}/wynik.json; czas {summary['wall_seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
