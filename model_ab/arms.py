"""Ramiona testu modelowego (E-005/E-007): nazwy, pary kontroli rownych krokow. Sama stdlib, bez torcha.

Ramie = nazwa tokenizera (plik `$BUNDLE/tokenizers/<nazwa>.json`, katalog `tok/<nazwa>`, przebiegi `runs/<nazwa>/s<ziarno>`).
Kontrola rownych krokow: ramie X (zwykle bez superslow, wiecej tokenow-krokow przy rownych bajtach) trenowane
dokladnie tyle krokow, ile ma partner P (z superslowami). Przebieg ma nazwe `X-eqsteps`, korzysta z tokenizacji `tok/X`.
Zapis w srodowisku: E005_EQSTEPS="X:P Y:Q".
"""

from __future__ import annotations

import json
from pathlib import Path

SUFFIX = "-eqsteps"


def eq_name(arm: str) -> str:
    return f"{arm}{SUFFIX}"


def is_eq(name: str) -> bool:
    return name.endswith(SUFFIX)


def base_arm(name: str) -> str:
    return name[: -len(SUFFIX)] if is_eq(name) else name


def parse_eqsteps(spec: str) -> list[tuple[str, str]]:
    """'X:P Y:Q' (spacje lub przecinki) -> [(X, P), (Y, Q)]. Blad przy zlym formacie, powtorzeniu X albo X == P."""
    pairs: list[tuple[str, str]] = []
    for tok in spec.replace(",", " ").split():
        x, sep, p = tok.partition(":")
        if not sep or not x or not p or x == p or ":" in p:
            raise ValueError(f"zla para kontroli rownych krokow: {tok!r} (oczekiwane X:P)")
        if x in [a for a, _ in pairs]:
            raise ValueError(f"ramie {x} wystepuje w dwoch parach")
        pairs.append((x, p))
    return pairs


def steps_cap(max_steps: int, steps_from: str, tps: int, order: list[str] | None = None) -> int:
    """Limit krokow kontroli rownych krokow: z --max-steps albo z liczby krokow partnera (meta.json jego tokenizacji). 0 = brak limitu."""
    if max_steps and steps_from:
        raise SystemExit("podaj tylko jedno z --max-steps / --steps-from")
    if steps_from:
        meta = json.loads((Path(steps_from) / "meta.json").read_text())
        # tokeny partnera z TYCH SAMYCH shardow, ktore czyta trening (przy --max-shards to podzbior w kolejnosci z ziarna)
        tokens = sum(int(meta["shards"][x]["tokens"]) for x in order) if order else int(meta["train_tokens"])
        return (tokens - 1) // tps
    return max_steps


def apply_steps_cap(steps_full: int, cap: int) -> int:
    if cap and cap > steps_full:
        raise SystemExit(f"limit krokow {cap} > krokow calego budzetu bajtow {steps_full}: ten tokenizer ma MNIEJ krokow niz partner, "
                         "kontrola rownych krokow ma sens tylko dla ramienia z wiecej krokami")
    return cap or steps_full
