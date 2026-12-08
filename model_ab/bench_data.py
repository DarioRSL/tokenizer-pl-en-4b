"""Przygotowanie danych do benchmarkow zadaniowych (bench_tasks.py): pobranie z Hugging Face, normalizacja do jsonl.

Uruchamiane LOKALNIE (wymaga pyarrow do parquetow; `datasets` nie jest potrzebne). Na podzie GPU nie trzeba nic pobierac:
wystarczy katalog wynikowy (domyslnie artifacts/bench-data/, bez podkatalogu _raw) skopiowany razem z paczka.

Uzycie (z korzenia repo):
  python -m model_ab.bench_data --out artifacts/bench-data [--max-n 2000] [--seed 20261208] [--tasks a,b] [--max-bytes 4000]

Co robi:
- przypina rewizje zbiorow (sha z API HF, pobiera przez resolve/<sha>/...), cache surowych plikow w <out>/_raw,
- zapisuje <out>/<zadanie>.jsonl, jeden schemat: {"id", "ctx", "choices": [...], "label": int, "group": opcjonalnie},
  separator (spacja / koniec linii) jest ZAWSZE po stronie odpowiedzi (choices zaczynaja sie od " " albo od bialego znaku),
  ctx nie konczy sie bialym znakiem,
- losuje z ustalonym ziarnem (random.Random(f"bench-{zadanie}-{seed}")), filtruje po BAJTACH (ctx + najdluzsza odpowiedz <= --max-bytes),
  wiec zestaw przykladow jest ten sam dla kazdego tokenizera,
- zapisuje <out>/manifest.json: id zbioru, rewizja, plik zrodlowy, split, licencja z karty (albo "brak na karcie"), tlumaczenie maszynowe,
  liczby przykladow, sha256 i rozmiar kazdego jsonl, poziom losowosci, wynik kontroli rozlacznosci ze specyfikacjami danych treningu,
- KONTROLA ROZLACZNOSCI (asercja): zaden z uzytych id zbiorow nie wystepuje w model_ab/data_spec*.json, model_ab/smoke_spec.json,
  data/*.json ani artifacts/*/manifests/*.json (po id repo, bez rozrozniania wielkosci liter). To NIE wyklucza obecnosci tresci w crawlach
  (fineweb, finepdfs) ani w kodzie z GitHuba; ta mozliwosc jest taka sama dla wszystkich ramion.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HF = "https://huggingface.co"
DEFAULT_SEED = 20261208
LETTERS = "ABCD"


# ---------------------------------------------------------------------------------------------------------------------
# pobieranie
# ---------------------------------------------------------------------------------------------------------------------
def _get(url: str, retries: int = 4) -> bytes:
    last: Exception | None = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "tokenizer-lab-bench/1"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001 - ponawiamy przy dowolnym bledzie sieci
            last = e
            time.sleep(2 * (i + 1))
    raise SystemExit(f"nie pobrano {url}: {last}")


_REV: dict[str, dict] = {}


def repo_info(repo: str) -> dict:
    if repo not in _REV:
        _REV[repo] = json.loads(_get(f"{HF}/api/datasets/{repo}"))
    return _REV[repo]


def fetch(repo: str, path: str, raw: Path) -> Path:
    """Pobiera plik z przypietej rewizji do cache; zwraca sciezke lokalna."""
    sha = repo_info(repo)["sha"]
    dest = raw / repo.replace("/", "__") / sha[:10] / path.replace("/", "__")
    if not dest.exists() or dest.stat().st_size == 0:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(_get(f"{HF}/datasets/{repo}/resolve/{sha}/{path}"))
    return dest


def card_license(repo: str) -> str:
    info = repo_info(repo)
    lic = (info.get("cardData") or {}).get("license")
    if isinstance(lic, list):
        lic = ",".join(lic)
    if lic:
        return str(lic)
    tags = [t for t in info.get("tags", []) if t.startswith("license:")]
    return tags[0].split(":", 1)[1] if tags else "brak na karcie"


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").split("\n") if x.strip()]


def read_parquet(p: Path) -> list[dict]:
    try:
        import pyarrow.parquet as pq
    except ImportError as e:
        raise SystemExit("brak pyarrow (pip install pyarrow); skrypt pobierajacy dziala lokalnie, nie na podzie") from e
    return pq.read_table(p).to_pylist()


# ---------------------------------------------------------------------------------------------------------------------
# normalizacja tekstu
# ---------------------------------------------------------------------------------------------------------------------
def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def clean_ws(s: str) -> str:
    """NFC, ciagi spacji/tabow -> jedna spacja, strip (konce linii wewnatrz zostaja)."""
    return re.sub(r"[ \t]+", " ", nfc(s)).strip()


def hs_preprocess(text: str) -> str:
    """Czyszczenie HellaSwag jak w lm-evaluation-harness (usuniecie znacznikow [title], [header] itd.)."""
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return clean_ws(text.replace("  ", " "))


# ---------------------------------------------------------------------------------------------------------------------
# konstruktory zadan: kazdy zwraca liste {"id","ctx","choices","label"[, "group"]} z PELNEGO zrodla (bez losowania)
# ---------------------------------------------------------------------------------------------------------------------
def mc(id_, ctx, answers, label, group=None, sep=" ") -> dict | None:
    answers = [clean_ws(a) for a in answers]
    ctx = nfc(ctx).rstrip()
    if not ctx or any(not a for a in answers) or not (0 <= int(label) < len(answers)):
        return None
    ex = {"id": str(id_), "ctx": ctx, "choices": [sep + a for a in answers], "label": int(label)}
    if group:
        ex["group"] = str(group)
    return ex


def build_hellaswag(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        ctx = hs_preprocess(f"{r['activity_label']}: {r['ctx_a']} {str(r['ctx_b']).strip().capitalize()}")
        e = mc(r.get("id", r.get("ind")), ctx, [hs_preprocess(x) for x in r["endings"]], int(r["label"]))
        if e:
            out.append(e)
    return out


def build_arc(rows: list[dict], q: str, a: str) -> list[dict]:
    out = []
    for r in rows:
        labs = [str(x) for x in r["choices"]["label"]]
        if str(r["answerKey"]) not in labs:
            continue
        e = mc(r["id"], f"{q}: {clean_ws(r['question'])}\n{a}:", list(r["choices"]["text"]), labs.index(str(r["answerKey"])))
        if e:
            out.append(e)
    return out


def build_piqa(rows: list[dict]) -> list[dict]:
    out = []
    for i, r in enumerate(rows):
        e = mc(i, f"Question: {clean_ws(r['goal'])}\nAnswer:", [r["sol1"], r["sol2"]], int(r["label"]))
        if e:
            out.append(e)
    return out


def build_lambada(rows: list[dict]) -> list[dict]:
    out = []
    for i, r in enumerate(rows):
        text = nfc(r["text"]).strip()
        ctx, _, last = text.rpartition(" ")
        if ctx and last:
            out.append({"id": str(i), "ctx": ctx.rstrip(), "choices": [" " + last], "label": 0})
    return out


def build_belebele(rows: list[dict]) -> list[dict]:
    out = []
    for i, r in enumerate(rows):
        ctx = f"Fragment: {clean_ws(r['flores_passage'])}\nPytanie: {clean_ws(r['question'])}\nOdpowiedź:"
        e = mc(f"{r['link']}#{r['question_number']}", ctx, [r[f"mc_answer{k}"] for k in range(1, 5)], int(r["correct_answer_num"]) - 1)
        if e:
            out.append(e)
    return out


def build_gmmlu(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        opts = [r["option_a"], r["option_b"], r["option_c"], r["option_d"]]
        e = mc(r["sample_id"], f"Pytanie: {clean_ws(r['question'])}\nOdpowiedź:", opts, LETTERS.index(r["answer"]), group=r["subject_category"])
        if e:
            out.append(e)
    return out


def read_tsv(p: Path) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def build_gpiqa(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        e = mc(r["example_id"], nfc(r["prompt"]), [r["solution0"], r["solution1"]], int(r["label"]))
        if e:
            out.append(e)
    return out


def _ws_split(text: str) -> tuple[str, str]:
    body = text.rstrip()
    return body, text[len(body):]


def build_code_bug(rows: list[dict], rng: random.Random) -> list[dict]:
    """Poprawne rozwiazanie vs wersja z bledem (HumanEvalPack). Bialy znak konczacy prompt idzie do odpowiedzi."""
    out = []
    for r in rows:
        body, tail = _ws_split(r["prompt"])
        good, bad = tail + r["canonical_solution"], tail + r["buggy_solution"]
        if good.strip() == bad.strip() or not good.strip():
            continue
        pair = [good, bad]
        label = 0
        if rng.random() < 0.5:
            pair, label = pair[::-1], 1
        out.append({"id": r["task_id"], "ctx": body, "choices": pair, "label": label, "group": r["bug_type"]})
    return out


def build_code_xsol(rows: list[dict], rng: random.Random, k: int = 4) -> list[dict]:
    """Poprawne rozwiazanie vs rozwiazania INNYCH zadan (test, czy model uzywa promptu: nazwa funkcji, docstring)."""
    out = []
    sols = [(r["prompt"], r["canonical_solution"]) for r in rows]
    for i, r in enumerate(rows):
        body, tail = _ws_split(r["prompt"])
        others = rng.sample([j for j in range(len(rows)) if j != i], k - 1)
        cand = [tail + r["canonical_solution"]] + [tail + sols[j][1] for j in others]
        order = list(range(k))
        rng.shuffle(order)
        out.append({"id": r["task_id"], "ctx": body, "choices": [cand[o] for o in order], "label": order.index(0)})
    return out


# ---------------------------------------------------------------------------------------------------------------------
# rejestr zadan
# ---------------------------------------------------------------------------------------------------------------------
def _hf_rows(repo, path, raw):
    p = fetch(repo, path, raw)
    return read_parquet(p) if path.endswith(".parquet") else (read_tsv(p) if path.endswith(".tsv") else read_jsonl(p))


PROV_X = ("tlumaczenie na polski wg artykulu arXiv 2410.08928 (EU20-HellaSwag/ARC); karta HF zawiera tylko cytowanie, "
          "metoda (usluga tlumaczeniowa) wynika z artykulu, nie z karty - NIEZWERYFIKOWANA co do jakosci")
PROV_BELEBELE = "pasaz z FLORES-200 (tlumaczenie ludzkie), pytania i odpowiedzi adnotowane przez ludzi (karta HF)"
PROV_GMMLU = "tlumaczenie maszynowe MMLU + czesc tlumaczen profesjonalnych i post-edycji spolecznosci (karta HF)"
PROV_GPIQA = "pisane przez native speakerow (4,1% z pomoca LLM), walidowane przez native speakerow (karta HF); poza tym ~100 przykladow"


def task_specs() -> list[dict]:
    """Opis zadan: id zbioru, plik, split, builder, poziom losowosci liczony z danych, uwagi."""
    specs: list[dict] = [
        dict(task="en_hellaswag", repo="Rowan/hellaswag", file="data/validation-00000-of-00001.parquet", split="validation", lang="en",
             build=build_hellaswag, note="oryginalny angielski HellaSwag, czyszczenie jak w lm-eval-harness; licencja w karcie HF nie podana"),
        dict(task="en_arc_easy", repo="allenai/ai2_arc", file="ARC-Easy/test-00000-of-00001.parquet", split="test", lang="en",
             build=lambda r: build_arc(r, "Question", "Answer")),
        dict(task="en_arc_challenge", repo="allenai/ai2_arc", file="ARC-Challenge/test-00000-of-00001.parquet", split="test", lang="en",
             build=lambda r: build_arc(r, "Question", "Answer"), note="zwykle ~losowo przy 125M"),
        dict(task="en_piqa", repo="baber/piqa", file="piqa_validation.parquet", split="validation", lang="en",
             build=build_piqa, note="kopia PIQA (1838 = rozmiar dev), karta HF nie istnieje, licencja nieznana"),
        dict(task="en_lambada", repo="EleutherAI/lambada_openai", file="data/lambada_test.jsonl", split="test", lang="en",
             build=build_lambada, kind="lambada", note="ostatnie slowo: miara glowna = bity slowa docelowego; acc (zachlanne) pomocnicza"),
        dict(task="pl_hellaswag", repo="Eurolingua/hellaswagx", file="hellaswag_PL_validation.jsonl", split="validation", lang="pl",
             build=build_hellaswag, provenance=PROV_X, note="tlumaczenie HellaSwag (czesc activity_label zostala po angielsku)"),
        dict(task="pl_arc_easy", repo="Eurolingua/arcx", file="arc_easy_PL_test.jsonl", split="test", lang="pl",
             build=lambda r: build_arc(r, "Pytanie", "Odpowiedź"), provenance=PROV_X, note="tlumaczenie ARC-Easy"),
        dict(task="pl_arc_challenge", repo="Eurolingua/arcx", file="arc_challenge_PL_test.jsonl", split="test", lang="pl",
             build=lambda r: build_arc(r, "Pytanie", "Odpowiedź"), provenance=PROV_X, note="tlumaczenie ARC-Challenge; ~losowo przy 125M"),
        dict(task="pl_belebele", repo="facebook/belebele", file="data/pol_Latn.jsonl", split="test (jedyny)", lang="pl",
             build=build_belebele, provenance=PROV_BELEBELE, note="rozumienie tekstu; ~losowo przy 125M"),
        dict(task="pl_mmlu", repo="CohereLabs/Global-MMLU", file="pl/test-00000-of-00001.parquet", split="test", lang="pl",
             build=build_gmmlu, provenance=PROV_GMMLU, note="Global-MMLU pl; kontrola, ~losowo przy 125M; wynik per grupa (kategoria przedmiotu)"),
        dict(task="pl_piqa", repo="mrlbenchmarks/global-piqa-nonparallel", file="data/nonparallel_pol_latn.tsv", split="(jedyny)", lang="pl",
             build=build_gpiqa, provenance=PROV_GPIQA, note="Global-PIQA, przyklady pisane po polsku, tylko ~100 przykladow: acc bardzo szumne, patrz bpb_odp"),
    ]
    for lang, name in (("python", "py"), ("js", "js"), ("java", "java"), ("cpp", "cpp"), ("go", "go"), ("rust", "rust")):
        specs.append(dict(task=f"code_bug_{name}", repo="bigcode/humanevalpack", file=f"{lang}/test-00000-of-00001.parquet", split="test", lang="code",
                          build="bug", note="poprawne vs bledne rozwiazanie (HumanEvalPack); bledy zmieniaja dlugosc: patrz acc_byte i wynik per bug_type; kod NIE jest uruchamiany"))
    for lang, name in (("python", "py"), ("js", "js")):
        specs.append(dict(task=f"code_xsol_{name}", repo="bigcode/humanevalpack", file=f"{lang}/test-00000-of-00001.parquet", split="test", lang="code",
                          build="xsol", note="poprawne rozwiazanie vs 3 rozwiazania innych zadan (4 opcje); kod NIE jest uruchamiany"))
    return specs


def collect_strings(obj) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for k, v in obj.items() for s in collect_strings(k) + collect_strings(v)]
    if isinstance(obj, list):
        return [s for v in obj for s in collect_strings(v)]
    return []


def disjointness_check(repos: set[str]) -> dict:
    """Asercja: id zbiorow benchmarkow nie wystepuja w specyfikacjach/manifestach danych treningu."""
    files = sorted(set((ROOT / "model_ab").glob("data_spec*.json")) | {ROOT / "model_ab/smoke_spec.json"}
                   | set((ROOT / "data").glob("*.json")) | set((ROOT / "artifacts").glob("*/manifests/*.json")))
    checked, hits = [], []
    for f in files:
        if not f.exists():
            continue
        try:
            blob = "\n".join(collect_strings(json.loads(f.read_text(encoding="utf-8")))).lower()
        except Exception:  # noqa: BLE001
            blob = f.read_text(encoding="utf-8", errors="ignore").lower()
        checked.append(str(f.relative_to(ROOT)))
        for r in repos:
            if r.lower() in blob:
                hits.append({"file": str(f.relative_to(ROOT)), "repo": r})
    if hits:
        raise SystemExit(f"NAKLADANIE: zbiory benchmarkow wystepuja w danych treningu: {hits}")
    return {"checked_files": checked, "repos": sorted(repos), "hits": [], "note": "rozlacznosc po id repo; tresci w crawlach/GitHubie nie da sie wykluczyc (jednakowo dla ramion)"}


def build_task(sp: dict, raw: Path, max_n: int, seed: int, max_bytes: int) -> tuple[list[dict], dict]:
    rows = _hf_rows(sp["repo"], sp["file"], raw)
    rng = random.Random(f"bench-{sp['task']}-{seed}-build")
    b = sp["build"]
    full = b(rows) if callable(b) else (build_code_bug(rows, rng) if b == "bug" else build_code_xsol(rows, rng))
    kept = [e for e in full if len((e["ctx"] + max(e["choices"], key=lambda c: len(c.encode()))).encode()) <= max_bytes]
    ordr = list(range(len(kept)))
    random.Random(f"bench-{sp['task']}-{seed}").shuffle(ordr)
    sel = [kept[i] for i in ordr[:max_n]]
    info = {"n_source_rows": len(rows), "n_built": len(full), "n_dropped_long": len(full) - len(kept), "n_kept": len(sel)}
    return sel, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "bench-data"))
    ap.add_argument("--max-n", type=int, default=2000, help="maks. przykladow na zadanie (losowanie ze stalym ziarnem)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--max-bytes", type=int, default=4000, help="odrzuc przyklady, gdzie ctx + najdluzsza odpowiedz > N bajtow UTF-8 (jednakowo dla wszystkich tokenizerow)")
    ap.add_argument("--tasks", default="", help="lista nazw po przecinku (puste = wszystkie)")
    a = ap.parse_args()
    out = Path(a.out)
    raw = out / "_raw"
    out.mkdir(parents=True, exist_ok=True)
    specs = task_specs()
    if a.tasks:
        want = set(a.tasks.split(","))
        unknown = want - {s["task"] for s in specs}
        if unknown:
            raise SystemExit(f"nieznane zadania: {sorted(unknown)}")
        specs = [s for s in specs if s["task"] in want]
    disj = disjointness_check({s["repo"] for s in specs})
    man_tasks = {}
    for sp in specs:
        ex, info = build_task(sp, raw, a.max_n, a.seed, a.max_bytes)
        if not ex:
            raise SystemExit(f"{sp['task']}: zero przykladow")
        p = out / f"{sp['task']}.jsonl"
        p.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in ex), encoding="utf-8")
        chance = sum(1 / len(e["choices"]) for e in ex) / len(ex) if sp.get("kind") != "lambada" else 0.0
        ri = repo_info(sp["repo"])
        man_tasks[sp["task"]] = {
            "hf_id": sp["repo"], "revision": ri["sha"], "file": sp["file"], "split": sp["split"], "lang": sp["lang"],
            "license_card": card_license(sp["repo"]), "provenance": sp.get("provenance", "oryginal (angielski/kod)"),
            "kind": sp.get("kind", "mc"), "chance": round(chance, 4), "note": sp.get("note", ""), **info,
            "n_choices": sorted({len(e["choices"]) for e in ex}), "jsonl": p.name, "bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "n_special_like": sum(1 for e in ex if "<|" in e["ctx"] or any("<|" in c for c in e["choices"])),
        }
        print(f"{sp['task']:18s} n={info['n_kept']:5d} (zrodlo {info['n_source_rows']}, odrzucone dlugie {info['n_dropped_long']}) "
              f"los={chance:.3f} {man_tasks[sp['task']]['bytes'] / 1e3:.0f} kB", file=sys.stderr)
    manifest = {"seed": a.seed, "max_n": a.max_n, "max_bytes": a.max_bytes, "disjointness": disj, "tasks": man_tasks,
                "total_jsonl_bytes": sum(t["bytes"] for t in man_tasks.values())}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    raw_b = sum(f.stat().st_size for f in raw.rglob("*") if f.is_file()) if raw.exists() else 0
    print(f"gotowe: {len(man_tasks)} zadan, jsonl razem {manifest['total_jsonl_bytes'] / 1e6:.2f} MB, surowe _raw {raw_b / 1e6:.1f} MB (nie jedzie na pod)")


if __name__ == "__main__":
    main()
