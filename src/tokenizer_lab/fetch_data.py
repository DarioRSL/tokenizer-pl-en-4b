"""Pobieranie danych do pomiaru rozmiaru slownika: zestawy testowe i probka treningowa.

Co robi ten modul (po ludzku): ze zbiorow na Hugging Face wybiera dokumenty,
zapisuje je do `data/raw/` (poza gitem) i zapisuje w `data/manifest.json`
dokladny opis: skad (zbior + commit), ktore pliki (suma sha256 z Hub), ile
dokumentow, jaka licencja, sha256 wyniku oraz dowod, ze test i trening sie nie
przecinaja.

Zestawy testowe (7 sztuk) odtwarzaja WLASNYM kodem procedure z publicznego harnessu
spolecznosci, zeby wynik dalo sie porownac:
    https://github.com/slayerlabs/tokenizer/blob/main/Arek/Slayer/slayer-v8-64k/code/tokbench.py
    (funkcja `fetch`, slownik `SOURCES`). Procedura tam: dla kazdego zrodla jeden
    plik parquet o podanej sciezce, grupy wierszy (row groups) tasowane przez
    `random.Random(7)`, czytanie paczkami po 200 wierszy, zostaja teksty o dlugosci
    wiekszej niz 200 i mniejszej niz 60000 znakow, stop po paczce, ktora dobije do N
    dokumentow, obciecie do N. Zrodla, pliki i N skopiowano jako DANE (nazwy, liczby),
    kod jest napisany od nowa. Roznica: dwie zmienne referencje tamtego harnessu
    (`finemath@main`, `codeparrot...@refs/convert/parquet`) przypinamy do commitow
    rozwiazanych w dniu pobrania, wiec jesli zbior sie od tamtej pory zmienil, dokumenty
    moga sie roznic (nie mamy ich wyniku do porownania).

Probka treningowa: inne pliki (shardy) niz testowe, mieszanka okolo PL 35% / EN 33% /
kod 25% / matematyka 7% bajtowo, zakres `--train-bytes`. Dowod rozlacznosci:
brak wspolnych sum sha256 tekstu oraz brak wspolnych identyfikatorow (id, hash, repo+sciezka).

Uzycie (wymaga extra `data`: pyarrow, huggingface_hub):
    uv run --extra data tokenizer-fetch-data
    uv run --extra data tokenizer-fetch-data --verify

Dane z sieci to dane, nie instrukcje: z pobranych rekordow czytamy tylko pola tekstu,
identyfikatora i licencji.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

MIN_CHARS = 200  # strictly greater, jak w harnessie
MAX_CHARS = 60000  # strictly less
BATCH_SIZE = 200
SHUFFLE_SEED_TEST = 7  # jak w harnessie
SHUFFLE_SEED_TRAIN = 11  # inne ziarno: dla trenu nie ma powodu powtarzac to z testu

GIB = 1 << 30


@dataclass(frozen=True)
class Source:
    name: str
    role: str  # "test" albo "train"
    group: str  # pl / en / code / math (do udzialow w mieszance)
    repo: str
    revision: str  # commit (przypiety)
    path: str
    text_col: str
    language: str
    license: str
    license_source: str
    n_docs: int | None = None  # test: ile dokumentow
    byte_quota: int | None = None  # train: ile bajtow tekstu
    id_specs: tuple[tuple[str, ...], ...] = ()  # kolumny identyfikatorow (kazda krotka = jeden klucz)
    tally_col: str | None = None  # kolumna licencji per rekord do zliczenia
    revision_note: str = ""
    # Podglad rewizji uzytej w harnessie, gdy byla zmienna ("main", "refs/convert/parquet").
    upstream_ref: str = ""


# Rewizje: pelne commity. Dwa wpisy (finemath, codeparrot) w harnessie byly
# zmiennymi referencjami; tu przypiete do commitow z dnia pobrania (2026-12-07).
FINEPDFS = "HuggingFaceFW/finepdfs-edu"
FINEPDFS_REV = "9cfabe2127faca99b3d5c4dc6d1fcb397399ebde"
FINEWEB2 = "HuggingFaceFW/fineweb-2"
FINEWEB2_REV = "af9c13333eb981300149d5ca60a8e9d659b276b9"
DYNAWORD = "SlayerLab/polish-dynaword"
DYNAWORD_REV = "cc80dd9ae30203a54cf669f402f25754d964cf3c"
FWEDU = "HuggingFaceFW/fineweb-edu"
FWEDU_REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
FINEMATH = "HuggingFaceTB/finemath"
FINEMATH_REV = "e92b25a616738fe95dc186b64dfb19f9c8525594"
CODE_VALID = "codeparrot/codeparrot-clean-valid"
CODE_VALID_REV = "5b57998a7113db34fe3c7de7d462fc2cfcc356dc"
CODE_TRAIN = "codeparrot/codeparrot-clean-train"
CODE_TRAIN_REV = "f4f42bf1bad4d0264b6d6ababf95b267ab38b722"

LIC_ODC = "odc-by"
LIC_ODC_SRC = "karta zbioru (front matter: license: odc-by); warunki Common Crawl: do sprawdzenia"
LIC_CODE = "do sprawdzenia"
LIC_CODE_SRC = (
    "karta zbioru nie podaje licencji; kazdy plik ma kolumne `license` (licencja repo "
    "na GitHubie), rozklad w probce w polu license_tally"
)

SOURCES: tuple[Source, ...] = (
    # ---- zestawy testowe (te same zrodla, pliki i liczby co w harnessie) ----
    Source("pl_finepdfs_edu", "test", "pl", FINEPDFS, FINEPDFS_REV, "data/pol_Latn/train/000_00010.parquet",
           "text", "pl", LIC_ODC, LIC_ODC_SRC, n_docs=3000, id_specs=(("id",),)),
    Source("pl_fineweb2_late", "test", "pl", FINEWEB2, FINEWEB2_REV, "data/pol_Latn/train/001_00004.parquet",
           "text", "pl", LIC_ODC, LIC_ODC_SRC, n_docs=6000, id_specs=(("id",),)),
    Source("pl_wolne_lektury", "test", "pl", DYNAWORD, DYNAWORD_REV, "data/wolne_lektury/wolne_lektury.parquet",
           "text", "pl", "per-record (public domain, LAL 1.3, CC BY-SA 3.0 PL/3.0/4.0)",
           "karta zbioru: license other, per-record; karta podzbioru wolne_lektury.md",
           n_docs=1500, id_specs=(("id",),), tally_col="license"),
    Source("pl_dziennik_ustaw", "test", "pl", DYNAWORD, DYNAWORD_REV, "data/dziennik_ustaw/dziennik_ustaw.parquet",
           "text", "pl", "public-domain (official documents)",
           "karta podzbioru dziennik_ustaw.md (karta glowna: license other, per-record)",
           n_docs=2000, id_specs=(("id",),), tally_col="license"),
    Source("en_fineweb_edu", "test", "en", FWEDU, FWEDU_REV, "sample/100BT/013_00000.parquet",
           "text", "en", LIC_ODC, LIC_ODC_SRC, n_docs=4000, id_specs=(("id",),)),
    Source("math_finemath", "test", "math", FINEMATH, FINEMATH_REV,
           "finemath-4plus/train-00010-of-00064.parquet", "text", "en", LIC_ODC, LIC_ODC_SRC,
           n_docs=3000, id_specs=(("url",),), upstream_ref="main",
           revision_note="harness uzywal zmiennej referencji main; tu commit z 2026-12-07"),
    Source("code_python", "test", "code", CODE_VALID, CODE_VALID_REV, "default/train/0001.parquet",
           "content", "code(python)", LIC_CODE, LIC_CODE_SRC, n_docs=4000,
           id_specs=(("hash",), ("repo_name", "path")), tally_col="license",
           upstream_ref="refs/convert/parquet",
           revision_note="harness uzywal zmiennej referencji refs/convert/parquet; tu commit z 2026-12-07"),
    # ---- probka treningowa (inne shardy niz testowe) ----
    Source("train_pl_fineweb2", "train", "pl", FINEWEB2, FINEWEB2_REV, "data/pol_Latn/train/000_00000.parquet",
           "text", "pl", LIC_ODC, LIC_ODC_SRC, byte_quota=55_000_000, id_specs=(("id",),)),
    Source("train_pl_finepdfs_edu", "train", "pl", FINEPDFS, FINEPDFS_REV, "data/pol_Latn/train/000_00000.parquet",
           "text", "pl", LIC_ODC, LIC_ODC_SRC, byte_quota=30_000_000, id_specs=(("id",),)),
    Source("train_pl_wikipedia", "train", "pl", DYNAWORD, DYNAWORD_REV, "data/wikipedia/wikipedia.parquet",
           "text", "pl", "CC-BY-SA-3.0, CC-BY-SA-4.0 albo oba, per rekord",
           "karta podzbioru wikipedia.md (karta glowna: license other, per-record)",
           byte_quota=20_000_000, id_specs=(("id",),), tally_col="license"),
    Source("train_en_fineweb_edu", "train", "en", FWEDU, FWEDU_REV, "sample/100BT/000_00000.parquet",
           "text", "en", LIC_ODC, LIC_ODC_SRC, byte_quota=99_000_000, id_specs=(("id",),)),
    Source("train_code_python", "train", "code", CODE_TRAIN, CODE_TRAIN_REV, "default/partial-train/0000.parquet",
           "content", "code(python)", LIC_CODE, LIC_CODE_SRC, byte_quota=75_000_000,
           id_specs=(("hash",), ("repo_name", "path")), tally_col="license",
           revision_note="refs/convert/parquet przypiete do commitu z 2026-12-07"),
    Source("train_math_finemath", "train", "math", FINEMATH, FINEMATH_REV,
           "finemath-4plus/train-00000-of-00064.parquet", "text", "en", LIC_ODC, LIC_ODC_SRC,
           byte_quota=21_000_000, id_specs=(("url",),)),
)


def spec_name(cols: Iterable[str]) -> str:
    return "+".join(cols)


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class Selection:
    docs: list[dict] = field(default_factory=list)  # {"text", "ids": {spec: value}, "lic": str|None}
    dropped_excluded: int = 0  # odrzucone, bo tekst jest w zbiorze wykluczen (test)
    row_groups_read: int = 0


def select_docs(
    pf: Any,
    source: Source,
    *,
    seed: int,
    exclude_hashes: frozenset[str] = frozenset(),
    exclude_ids: frozenset[tuple[str, str, str]] = frozenset(),
) -> Selection:
    """Wybiera dokumenty z jednego pliku parquet (obiekt z `num_row_groups` i `iter_batches`).

    Test (`n_docs`): po paczce, ktora dobije do N, stop i obciecie do N.
    Trening (`byte_quota`): dokladamy dokument po dokumencie az do limitu bajtow
    tekstu UTF-8; teksty z `exclude_hashes` oraz dokumenty o identyfikatorze z `exclude_ids`
    (krotki: zbior HF, nazwa klucza, wartosc) pomijamy i liczymy. Ten sam adres URL moze
    miec w innym shardzie inny tekst (inny crawl), wiec sam hash tekstu nie wystarcza.
    """
    cols = [source.text_col]
    for spec in source.id_specs:
        cols += [c for c in spec if c not in cols]
    if source.tally_col and source.tally_col not in cols:
        cols.append(source.tally_col)

    groups = list(range(pf.num_row_groups))
    random.Random(seed).shuffle(groups)

    sel = Selection()
    seen_in_selection: set[str] = set()
    total_bytes = 0
    done = False
    for g in groups:
        sel.row_groups_read += 1
        for batch in pf.iter_batches(batch_size=BATCH_SIZE, row_groups=[g], columns=cols):
            data = {c: batch.column(c).to_pylist() for c in cols}
            for i, text in enumerate(data[source.text_col]):
                if not text or not (MIN_CHARS < len(text) < MAX_CHARS):
                    continue
                h = text_hash(text)
                ids = {spec_name(sp): "|".join(str(data[c][i]) for c in sp) for sp in source.id_specs}
                if h in exclude_hashes or any((source.repo, k, v) in exclude_ids for k, v in ids.items()):
                    sel.dropped_excluded += 1
                    continue
                if source.byte_quota is not None and h in seen_in_selection:
                    continue  # duplikat wewnatrz probki treningowej
                if source.byte_quota is not None:
                    seen_in_selection.add(h)
                lic = str(data[source.tally_col][i]) if source.tally_col else None
                sel.docs.append({"text": text, "ids": ids, "lic": lic})
                if source.byte_quota is not None:
                    total_bytes += len(text.encode("utf-8"))
                    if total_bytes >= source.byte_quota:
                        done = True
                        break
            if done:
                break
            if source.n_docs is not None and len(sel.docs) >= source.n_docs:
                done = True
                break
        if done:
            break
    if source.n_docs is not None:
        sel.docs = sel.docs[: source.n_docs]
    return sel


def as_txt(docs: list[dict]) -> str:
    """Jeden dokument po drugim; kazdy konczy sie znakiem nowej linii."""
    return "".join(d["text"] if d["text"].endswith("\n") else d["text"] + "\n" for d in docs)


def write_selection(source: Source, sel: Selection, out_dir: Path) -> dict:
    """Zapisuje wybrane dokumenty i zwraca opis wyniku (sciezki, bajty, sha256)."""
    sub = out_dir / source.role
    sub.mkdir(parents=True, exist_ok=True)
    txt_path = sub / f"{source.name}.txt"
    txt_path.write_text(as_txt(sel.docs), encoding="utf-8", newline="")
    result = {
        "txt": str(txt_path),
        "txt_sha256": sha256_file(txt_path),
        "txt_bytes": txt_path.stat().st_size,
    }
    if source.role == "test":
        jl = sub / f"{source.name}.jsonl"
        with jl.open("w", encoding="utf-8", newline="") as w:
            for d in sel.docs:
                w.write(json.dumps({"text": d["text"], "src": f"{source.repo}@{source.revision[:8]}/{source.path}"},
                                   ensure_ascii=False) + "\n")
        result.update({"jsonl": str(jl), "jsonl_sha256": sha256_file(jl)})
    return result


def doc_bytes(docs: list[dict]) -> int:
    return sum(len(d["text"].encode("utf-8")) for d in docs)


def id_keys(sels: dict[str, Selection], by_name: dict[str, Source]) -> set[tuple[str, str, str]]:
    """Identyfikatory dokumentow jako krotki (zbior HF, nazwa klucza, wartosc)."""
    keys = set()
    for name, s in sels.items():
        for d in s.docs:
            for spec, value in d["ids"].items():
                keys.add((by_name[name].repo, spec, value))
    return keys


def disjointness(test: dict[str, Selection], train: dict[str, Selection], by_name: dict[str, Source]) -> dict:
    """Dowod rozlacznosci: wspolne sumy sha256 tekstu i wspolne identyfikatory."""
    test_hashes = {text_hash(d["text"]) for s in test.values() for d in s.docs}
    train_hashes = {text_hash(d["text"]) for s in train.values() for d in s.docs}
    t_ids, r_ids = id_keys(test, by_name), id_keys(train, by_name)
    shared_ids = t_ids & r_ids
    same_file = [
        (a, b) for a, sa in by_name.items() for b, sb in by_name.items()
        if sa.role == "test" and sb.role == "train" and sa.repo == sb.repo and sa.path == sb.path
    ]
    by_spec = collections.Counter(spec for _, spec, _ in shared_ids)
    return {
        "method": "sha256 tekstu dokumentu (UTF-8) i identyfikatory zrodlowe (id, hash, url, repo+sciezka) "
                  "w obrebie tego samego zbioru HF",
        "test_docs": sum(len(s.docs) for s in test.values()),
        "train_docs": sum(len(s.docs) for s in train.values()),
        "shared_text_sha256": len(test_hashes & train_hashes),
        "shared_ids": len(shared_ids),
        "shared_ids_by_key": dict(by_spec),
        "same_file_test_and_train": same_file,
        "train_docs_dropped_as_in_test": sum(s.dropped_excluded for s in train.values()),
        "disjoint": not (test_hashes & train_hashes) and not shared_ids and not same_file,
    }


def mix_shares(train: dict[str, Selection], by_name: dict[str, Source]) -> dict:
    per_group: collections.Counter = collections.Counter()
    for name, s in train.items():
        per_group[by_name[name].group] += doc_bytes(s.docs)
    total = sum(per_group.values()) or 1
    return {
        "bytes_total": total,
        "bytes_by_group": dict(per_group),
        "share_pct_by_group": {g: round(100 * b / total, 2) for g, b in per_group.items()},
        "target_pct": {"pl": 35, "en": 33, "code": 25, "math": 7},
    }


# ---------------------------------------------------------------------------
# Czesc sieciowa (importy leniwe, zeby testy i pytest dzialaly bez extra `data`).
# ---------------------------------------------------------------------------


def open_parquet(source: Source):
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq

    rev = source.revision.replace("/", "%2F")
    f = HfFileSystem().open(f"datasets/{source.repo}@{rev}/{source.path}", "rb", block_size=16 << 20)
    return pq.ParquetFile(f)


def hub_file_meta(source: Source) -> dict:
    """sha256 i rozmiar pliku z metadanych Hub (LFS). Nie liczymy lokalnie: czytamy strumieniowo."""
    from huggingface_hub import HfApi

    info = HfApi().get_paths_info(source.repo, [source.path], repo_type="dataset", revision=source.revision)[0]
    lfs = getattr(info, "lfs", None)
    return {
        "path": source.path,
        "size": getattr(info, "size", None),
        "sha256": getattr(lfs, "sha256", None) if lfs else None,
        "sha256_kind": "metadane LFS z Hub (nie liczone lokalnie, plik czytany strumieniowo)",
    }


def run(out_dir: Path, manifest_path: Path) -> dict:
    by_name = {s.name: s for s in SOURCES}
    tests: dict[str, Selection] = {}
    trains: dict[str, Selection] = {}
    outputs: dict[str, dict] = {}
    metas: dict[str, dict] = {}

    for s in SOURCES:
        if s.role != "test":
            continue
        print(f"[test] {s.name}", flush=True)
        tests[s.name] = select_docs(open_parquet(s), s, seed=SHUFFLE_SEED_TEST)
        outputs[s.name] = write_selection(s, tests[s.name], out_dir)
        metas[s.name] = hub_file_meta(s)
        print(f"  docs={len(tests[s.name].docs)} bytes={doc_bytes(tests[s.name].docs)}", flush=True)

    exclude = frozenset(text_hash(d["text"]) for sel in tests.values() for d in sel.docs)
    exclude_ids = frozenset(id_keys(tests, by_name))
    for s in SOURCES:
        if s.role != "train":
            continue
        print(f"[train] {s.name}", flush=True)
        trains[s.name] = select_docs(open_parquet(s), s, seed=SHUFFLE_SEED_TRAIN, exclude_hashes=exclude,
                                  exclude_ids=exclude_ids)
        outputs[s.name] = write_selection(s, trains[s.name], out_dir)
        metas[s.name] = hub_file_meta(s)
        print(f"  docs={len(trains[s.name].docs)} bytes={doc_bytes(trains[s.name].docs)}", flush=True)

    manifest = build_manifest(tests, trains, outputs, metas, by_name)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"manifest: {manifest_path}  rozlaczne: {manifest['disjointness']['disjoint']}")
    return manifest


def build_manifest(
    tests: dict[str, Selection],
    trains: dict[str, Selection],
    outputs: dict[str, dict],
    metas: dict[str, dict],
    by_name: dict[str, Source],
) -> dict:
    mix = mix_shares(trains, by_name) if trains else {}
    sources = []
    for name, s in by_name.items():
        sel = tests.get(name) or trains.get(name)
        if sel is None:
            continue
        entry = {
            "name": name,
            "role": s.role,
            "group": s.group,
            "repo_id": s.repo,
            "revision": s.revision,
            "language": s.language,
            "license": s.license,
            "license_source": s.license_source,
            "files": [metas[name]],
            "selection": {
                "procedure": f"row groups tasowane random.Random({SHUFFLE_SEED_TEST if s.role == 'test' else SHUFFLE_SEED_TRAIN}), "
                             f"paczki po {BATCH_SIZE}, filtr {MIN_CHARS} < znaki < {MAX_CHARS}",
                "n_docs_target": s.n_docs,
                "byte_quota": s.byte_quota,
                "docs": len(sel.docs),
                "bytes_utf8": doc_bytes(sel.docs),
                "row_groups_read": sel.row_groups_read,
                "dropped_as_in_test_by_hash_or_id": sel.dropped_excluded,
            },
            "output": outputs[name],
        }
        if s.role == "train" and mix:
            entry["share_pct_of_sample"] = round(100 * doc_bytes(sel.docs) / mix["bytes_total"], 2)
        if s.upstream_ref:
            entry["upstream_ref_in_harness"] = s.upstream_ref
        if s.revision_note:
            entry["revision_note"] = s.revision_note
        if s.tally_col:
            tally = collections.Counter(d["lic"] for d in sel.docs)
            entry["license_tally"] = dict(tally.most_common(15))
            entry["license_tally_other_kinds"] = max(0, len(tally) - 15)
        sources.append(entry)
    return {
        "version": 1,
        "created": dt.date.today().isoformat(),
        "harness_reference": "https://github.com/slayerlabs/tokenizer/blob/main/Arek/Slayer/slayer-v8-64k/code/tokbench.py",
        "sources": sources,
        "train_mix": mix,
        "disjointness": disjointness(tests, trains, by_name) if tests and trains else {},
        "excluded_from_training": [n for n, s in by_name.items() if s.role == "test"],
        "notes": [
            "Surowe dane w data/raw/ (poza gitem). W gicie tylko ten manifest.",
            "sha256 plikow zrodlowych pochodzi z metadanych Hub (LFS), nie z lokalnego pobrania.",
            "Licencja 'do sprawdzenia' = karta zbioru jej nie podaje.",
        ],
    }


def verify(manifest_path: Path) -> int:
    """Sprawdza sumy sha256 wynikow zapisanych w manifescie. Rozbieznosc = kod 1."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad = 0
    for s in manifest["sources"]:
        for key, sha_key in (("txt", "txt_sha256"), ("jsonl", "jsonl_sha256")):
            if key in s["output"]:
                p = Path(s["output"][key])
                ok = p.is_file() and sha256_file(p) == s["output"][sha_key]
                print(("OK   " if ok else "ZLE  ") + str(p))
                bad += not ok
    return 1 if bad else 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pobiera zestawy testowe i probke treningowa (pilot).")
    p.add_argument("--out", type=Path, default=Path("data/raw"))
    p.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    p.add_argument("--verify", action="store_true", help="tylko sprawdz sumy sha256 wg manifestu")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.verify:
        return verify(args.manifest)
    try:
        run(args.out, args.manifest)
    except ImportError as e:
        print(f"Brak biblioteki ({e}). Uruchom: uv run --extra data tokenizer-fetch-data", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
