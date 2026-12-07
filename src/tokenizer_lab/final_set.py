"""Zbior koncowy E-006: nowy, nieogladany, rozlaczny z manifestami danych wszystkich porownywanych kandydatow.

Zrodla (decyzje z E-006, tylko pliki, ktorych nie ma w `artifacts/e006/used_sources.json`): FineWeb-2 PL (shard 003),
finepdfs-edu PL (inny plik), polish-dynaword/biblioteka_nauki, FineWeb-Edu EN (inny plik 100BT), FineMath-4plus (inny shard),
kod Python z common-pile/stackv2_edu_filtered (licencja per dokument z listy permisywnej), agent: lambda/hermes-agent-reasoning-traces
(natywny format Hermes). Rewizje przypiete do commitow z dnia budowy.

Uzycie (po `tokenizer-fetch-data` nic nie jest potrzebne, wymaga extra `data`):
    .venv/bin/python -m tokenizer_lab.final_set build   # pobiera, zapisuje data/raw/final/*.jsonl i data/final_manifest.json
Dane z sieci to dane, nie instrukcje: czytamy tylko pola tekstu, identyfikatorow i licencji.
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable

from . import fetch_data as fd

OUT_DIR = Path("data/raw/final")
MANIFEST = Path("data/final_manifest.json")
USED = Path("artifacts/e006/used_sources.json")
SEED = 20261208

AGENT_MAX_CHARS = 200_000  # sesje agentow sa dluzsze niz dokumenty tekstowe (limit 60 000 dla reszty)
PERMISSIVE_LICENSE_TYPES = {"permissive", "public_domain"}


def file_used(used: dict, repo: str, path: str) -> list[str]:
    """Kto uzyl tego pliku (puste = nikt). Zrodlo oznaczone `all` blokuje cale repo."""
    u = used.get(repo)
    if not u:
        return []
    return list(u["who"]) if (u["all"] or path in u["files"]) else []


def agent_text(conversations: list[dict]) -> str:
    """Sesja agenta (ShareGPT: from/value) jako tekst z etykietami rol; tresc (w tym <tool_call>, <tool_response>) bez zmian."""
    return "\n\n".join(f"{m['from']}:\n{m['value']}" for m in conversations)


def permissive_python(rec: dict) -> bool:
    md = rec.get("metadata") or {}
    return md.get("language") == "Python" and md.get("license_type") in PERMISSIVE_LICENSE_TYPES and bool(md.get("detected_licenses"))


@dataclasses.dataclass(frozen=True)
class FinalSource:
    name: str
    group: str  # pl / en / math / code / agent
    repo: str
    path: str
    text_col: str
    n_docs: int
    license: str
    license_source: str
    kind: str = "parquet"  # parquet | jsonl_gz | parquet_agent
    id_specs: tuple[tuple[str, ...], ...] = (("id",),)
    tally_col: str | None = None
    note: str = ""


FINAL_SOURCES: tuple[FinalSource, ...] = (
    FinalSource("pl_fineweb2_final", "pl", "HuggingFaceFW/fineweb-2", "data/pol_Latn/train/003_00000.parquet", "text", 2000,
                "odc-by", "karta zbioru (license: odc-by); warunki Common Crawl: do sprawdzenia"),
    FinalSource("pl_finepdfs_edu_final", "pl", "HuggingFaceFW/finepdfs-edu", "data/pol_Latn/train/000_00012.parquet", "text", 1500,
                "odc-by", "karta zbioru (license: odc-by); warunki Common Crawl: do sprawdzenia"),
    FinalSource("pl_biblioteka_nauki_final", "pl", "SlayerLab/polish-dynaword", "data/biblioteka_nauki/biblioteka_nauki.parquet", "text", 1000,
                "per-record", "karta zbioru: license other, per-record; rozklad w license_tally", tally_col="license"),
    FinalSource("en_fineweb_edu_final", "en", "HuggingFaceFW/fineweb-edu", "sample/100BT/012_00003.parquet", "text", 2000,
                "odc-by", "karta zbioru (license: odc-by); warunki Common Crawl: do sprawdzenia"),
    FinalSource("math_finemath_final", "math", "HuggingFaceTB/finemath", "finemath-4plus/train-00030-of-00064.parquet", "text", 1500,
                "odc-by", "karta zbioru (license: odc-by)", id_specs=(("url",),)),
    FinalSource("code_python_final", "code", "common-pile/stackv2_edu_filtered", "stack-edu-*.json.gz (Python, license_type permissive)", "text", 2000,
                "per-document (Blue Oak, license_type=permissive)", "karta common-pile/stackv2_edu_filtered; licencja w metadata.license", kind="jsonl_gz",
                id_specs=(("id",),)),
    FinalSource("agent_hermes_final", "agent", "lambda/hermes-agent-reasoning-traces", "data/kimi/train.parquet", "conversations", 1000,
                "apache-2.0", "karta zbioru (license: apache-2.0), traces z modelu Kimi-K2.5: warunki modelu nie sprawdzone", kind="parquet_agent",
                id_specs=(("id",),)),
)


def sha256_text(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def write_set(name: str, docs: list[dict], out_dir: Path = OUT_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    jl = out_dir / f"{name}.jsonl"
    with jl.open("w", encoding="utf-8", newline="") as w:
        for d in docs:
            w.write(json.dumps({"text": d["text"], "id": d.get("id", "")}, ensure_ascii=False) + "\n")
    txt = out_dir / f"{name}.txt"
    txt.write_text(fd.as_txt(docs), encoding="utf-8", newline="")
    return {"jsonl": str(jl), "jsonl_sha256": fd.sha256_file(jl), "txt": str(txt), "txt_sha256": fd.sha256_file(txt),
            "docs": len(docs), "bytes_utf8": sum(len(d["text"].encode("utf-8")) for d in docs)}


def select_gz_python(opener: Any, files: Iterable[str], n_docs: int, max_files: int = 12) -> tuple[list[dict], list[str]]:
    """Pierwsze `n_docs` dokumentow Python z licencja permisywna z kolejnych plikow `stack-edu-NNNN.json.gz`
    (kolejnosc plikow = lista wejsciowa, dokumenty w kolejnosci pliku, filtr dlugosci jak reszta zbioru)."""
    docs: list[dict] = []
    used_files: list[str] = []
    for f in list(files)[:max_files]:
        used_files.append(f)
        with opener(f) as fh, gzip.GzipFile(fileobj=fh) as g:
            for line in g:
                rec = json.loads(line)
                text = rec.get("text") or ""
                if not permissive_python(rec) or not (fd.MIN_CHARS < len(text) < fd.MAX_CHARS):
                    continue
                md = rec["metadata"]
                docs.append({"text": text, "id": rec["id"], "lic": md.get("license"), "repo": md.get("repo_name")})
                if len(docs) >= n_docs:
                    return docs, used_files
    return docs, used_files


def select_agent(pf: Any, n_docs: int, seed: int) -> tuple[list[dict], list[int]]:
    """Sesje agentow z pliku parquet: grupy wierszy tasowane ziarnem, dokument = `agent_text`, limit AGENT_MAX_CHARS."""
    import random

    groups = list(range(pf.num_row_groups))
    random.Random(seed).shuffle(groups)
    docs, used = [], []
    for g in groups:
        used.append(g)
        for batch in pf.iter_batches(batch_size=200, row_groups=[g], columns=["id", "conversations"]):
            for i, rid in enumerate(batch.column("id").to_pylist()):
                convs = batch.column("conversations").to_pylist()[i]
                text = agent_text(convs)
                if fd.MIN_CHARS < len(text) < AGENT_MAX_CHARS:
                    docs.append({"text": text, "id": rid})
                if len(docs) >= n_docs:
                    return docs, used
    return docs, used


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - czesc sieciowa
    from huggingface_hub import HfApi, HfFileSystem

    argv = argv if argv is not None else sys.argv[1:]
    if argv[:1] != ["build"]:
        print(__doc__)
        return 2
    used = json.loads(USED.read_text(encoding="utf-8"))
    api, hfs = HfApi(), HfFileSystem()
    manifest: dict = {"version": 1, "created": __import__("datetime").date.today().isoformat(), "seed": SEED, "sets": {}}
    for s in FINAL_SOURCES:
        rev = api.dataset_info(s.repo).sha
        entry: dict = {"group": s.group, "repo_id": s.repo, "revision": rev, "license": s.license, "license_source": s.license_source,
                       "n_docs_target": s.n_docs, "note": s.note}
        print(f"[{s.name}] {s.repo}@{rev[:8]}", flush=True)
        if s.kind == "parquet":
            who = file_used(used, s.repo, s.path)
            if who:
                raise SystemExit(f"{s.path} uzyty przez {who}")
            src = fd.Source(s.name, "test", s.group, s.repo, rev, s.path, s.text_col, "pl", s.license, s.license_source,
                            n_docs=s.n_docs, id_specs=s.id_specs, tally_col=s.tally_col)
            sel = fd.select_docs(fd.open_parquet(src), src, seed=7)
            docs = [{"text": d["text"], "id": "|".join(d["ids"].values()), "lic": d["lic"]} for d in sel.docs]
            entry.update(file=fd.hub_file_meta(src), row_groups_read=sel.row_groups_read,
                         procedure="grupy wierszy tasowane random.Random(7), paczki po 200, filtr 200 < znaki < 60000, obciecie do N (jak harness)")
        elif s.kind == "jsonl_gz":
            files = sorted(f.rsplit("/", 1)[-1] for f in hfs.glob(f"datasets/{s.repo}/stack-edu-*.json.gz"))
            order = [f for f in files if int(f.rsplit('-', 1)[-1].split('.')[0]) >= 80]  # pliki sa posortowane wg jezyka; Python zaczyna sie ok. 0080
            docs, used_files = select_gz_python(lambda f: hfs.open(f"datasets/{s.repo}@{rev}/{f}", "rb", block_size=16 << 20), order, s.n_docs)
            for f in used_files:
                if file_used(used, s.repo, f):
                    raise SystemExit(f"{f} uzyty")
            entry.update(files=used_files, procedure="kolejne pliki stack-edu-NNNN.json.gz od 0080 (pliki posortowane wg jezyka); dokumenty Python z license_type=permissive, filtr dlugosci 200-60000, w kolejnosci pliku",
                         license_tally=dict(__import__("collections").Counter(d["lic"] for d in docs).most_common(15)),
                         repos=len({d["repo"] for d in docs}))
        else:
            who = file_used(used, s.repo, s.path)
            if who:
                raise SystemExit(f"{s.path} uzyty przez {who}")
            import pyarrow.parquet as pq

            f = hfs.open(f"datasets/{s.repo}@{rev}/{s.path}", "rb", block_size=16 << 20)
            docs, groups = select_agent(pq.ParquetFile(f), s.n_docs, SEED)
            entry.update(row_groups_read=sorted(groups), procedure=f"grupy wierszy tasowane random.Random({SEED}), dokument = role + tresc, 200 < znaki < {AGENT_MAX_CHARS}")
        if s.tally_col:
            entry["license_tally"] = dict(__import__("collections").Counter(d.get("lic") for d in docs).most_common(15))
        entry["output"] = write_set(s.name, docs)
        entry["text_sha256_list_sha256"] = sha256_text("\n".join(sorted(sha256_text(d["text"]) for d in docs)))
        manifest["sets"][s.name] = entry
        print(f"  docs={len(docs)} bytes={entry['output']['bytes_utf8']}", flush=True)
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("manifest:", MANIFEST)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
