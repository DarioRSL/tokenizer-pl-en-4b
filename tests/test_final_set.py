"""Zbior koncowy (final_set): funkcje czyste, bez sieci."""
from __future__ import annotations

import gzip
import io
import json

from tokenizer_lab import final_set as fs


def test_file_used_blokuje_plik_albo_cale_repo():
    used = {"a/b": {"all": False, "files": ["x.parquet"], "who": ["our"]}, "c/d": {"all": True, "files": [], "who": ["v9"]}}
    assert fs.file_used(used, "a/b", "x.parquet") == ["our"]
    assert fs.file_used(used, "a/b", "y.parquet") == []
    assert fs.file_used(used, "c/d", "cokolwiek") == ["v9"]
    assert fs.file_used(used, "nie/ma", "x") == []


def test_agent_text_zachowuje_znaczniki_i_role():
    t = fs.agent_text([{"from": "human", "value": "hej"}, {"from": "gpt", "value": '<tool_call>\n{"name": "f"}\n</tool_call>'}])
    assert t.startswith("human:\nhej\n\ngpt:\n<tool_call>")


def test_select_gz_python_filtruje_jezyk_licencje_i_dlugosc():
    def rec(i, lang="Python", lt="permissive", n=300):
        return {"id": str(i), "text": "x" * n, "metadata": {"language": lang, "license_type": lt, "detected_licenses": ["MIT"], "license": "MIT", "repo_name": "r"}}
    rows = [rec(1), rec(2, lang="Swift"), rec(3, lt="copyleft"), rec(4, n=10), rec(5), rec(6)]
    raw = io.BytesIO()
    with gzip.GzipFile(fileobj=raw, mode="wb") as g:
        for r in rows:
            g.write((json.dumps(r) + "\n").encode())
    docs, files = fs.select_gz_python(lambda f: io.BytesIO(raw.getvalue()), ["f1", "f2"], n_docs=3)
    assert [d["id"] for d in docs] == ["1", "5", "6"] and files == ["f1"]
