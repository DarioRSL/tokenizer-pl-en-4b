"""Domena agentowa w fetch_data: bez sieci."""

from __future__ import annotations

import re

import pytest

from tokenizer_lab import fetch_data as fd
from test_fetch_data import FakeParquet, make_source


def test_zrodla_agentowe_licencje_i_przypiecia():
    assert {s.name for s in fd.AGENT_SOURCES} == {"train_agent_glaive", "train_agent_swe_traj"}
    for s in fd.AGENT_SOURCES:
        assert s.role == "train" and s.group == "agent"
        assert re.fullmatch(r"[0-9a-f]{40}", s.revision)
        assert s.license in {"apache-2.0", "cc-by-4.0"}  # nie NC, nie gated
        assert "nc" not in s.license.lower().split("-")[1:2]
        assert s.text_builder
    assert "APIGen-MT" not in " ".join(s.repo for s in fd.AGENT_SOURCES)


def test_domyslne_zrodla_pilota_bez_zmian():
    assert not any(s.group == "agent" for s in fd.SOURCES)
    assert sum(1 for s in fd.SOURCES if s.role == "train") == 6


def test_parse_mix_i_kwoty():
    mix = fd.parse_mix("pl=35,en=28,code=25,agent=7,math=5")
    assert mix == fd.DEFAULT_MIX
    bases = {s.name: s for s in fd.SOURCES if s.role == "train"} | {s.name: s for s in fd.AGENT_SOURCES}
    q = fd.mix_quotas(20, mix, bases)
    assert abs(sum(q.values()) - 20_000_000) <= len(q)
    assert abs(q["train_agent_glaive"] + q["train_agent_swe_traj"] - 1_400_000) <= 2
    assert abs(q["train_pl_fineweb2"] + q["train_pl_finepdfs_edu"] + q["train_pl_wikipedia"] - 7_000_000) <= 3
    with pytest.raises(ValueError):
        fd.parse_mix("pl=50,en=10")
    with pytest.raises(ValueError):
        fd.parse_mix("pl=35,xx=65")


def test_mix_z_agentem_bez_zrodel_agentowych_to_blad():
    bases = {s.name: s for s in fd.SOURCES if s.role == "train"}
    with pytest.raises(ValueError):
        fd.mix_quotas(20, fd.DEFAULT_MIX, bases)


def test_sanitize_i_render():
    t, n = fd.sanitize_specials("a<|endoftext|>b <|im_start|>x <| nie |> ||")
    assert n == 2 and "<|" not in t.replace("<| nie |>", "")
    assert fd.render_text("glaive", {"system": "S", "chat": "C"}) == "S\n\nC"
    traj = [{"role": "system", "text": None, "system_prompt": "sys"}, {"role": "ai", "text": "ls", "system_prompt": None}]
    assert fd.render_text("swe_traj", {"trajectory": traj}) == "[system]\nsys\n\n[ai]\nls"
    with pytest.raises(ValueError):
        fd.render_text("nieznany", {})


def test_select_docs_dla_zrodla_zlozonego():
    chat = "USER: hej " * 40 + "ASSISTANT: ok <|endoftext|>"
    groups = [{"system": ["SYSTEM: x" * 5] * 4, "chat": [chat] * 4}]
    src = make_source(role="train", group="agent", text_col="chat", text_cols=("system", "chat"),
                      text_builder="glaive", byte_quota=10**9, id_specs=())
    # duplikaty wewnatrz probki treningowej sa pomijane, wiec rozne teksty
    groups[0]["chat"] = [chat + str(i) for i in range(4)]
    sel = fd.select_docs(FakeParquet(groups), src, seed=1)
    assert len(sel.docs) == 4 and sel.specials_replaced == 4
    assert all("<|endoftext|>" not in d["text"] for d in sel.docs)


def test_flagi_cli_nie_dzialaja_z_pilotem(capsys):
    with pytest.raises(SystemExit):
        fd.parse_args(["--with-agent"])
    with pytest.raises(SystemExit):
        fd.parse_args(["--train-sample-id", "1", "--mix", "pl=35,en=28,code=25,agent=7,math=5"])
    a = fd.parse_args(["--train-sample-id", "1", "--train-mb", "20", "--with-agent"])
    assert a.with_agent and a.mix is None
