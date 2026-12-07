# tokenizer-pl-en-4b

**In English.** A small, public research repo that asks one question: for a Polish-English
model of about 4.2B parameters, is a 100k or 128k BPE vocabulary (same training recipe) worth
the extra embedding cost compared with 64k? It measures compression on Polish, English, code
and agent-style text, the NFC/NFD penalty, unused tokens, reversibility and special-token
injection. Documentation is in Polish; code identifiers are in English.

## Cel

Przygotowanie propozycji tokenizera dla modelu polsko-angielskiego o wielkosci okolo 4,2 mld
parametrow (spotkanie 08.12.2026, spolecznosc Fabryka AI). Tokenizer to "slownik" zamieniajacy
tekst na liczby, ktore czyta model. Zly slownik oznacza, ze ten sam tekst zajmuje wiecej
miejsca i uczenie jest drozsze.

## Teza

> Czy przejscie z slownika 64k na 100k lub 128k, **przy tym samym przepisie** (ten sam trening
> BPE, ten sam pretokenizer, te same dane), daje na polskim, angielskim, kodzie i tekstach
> agentowych zysk wart kosztu embeddingow?

Wiekszy slownik oznacza krotsze ciagi tokenow (zysk), ale tez wieksza macierz embeddingow
(koszt: slownik x wymiar modelu). Kompresja sama nie przesadza o jakosci modelu, wiec ten
projekt mierzy BILANS i jasno mowi, czego jeszcze nie wie.

## Struktura repo

```
README.md               ten plik
PROGI.md                progi decyzyjne, zamrazane PRZED pomiarem
pyproject.toml          konfiguracja projektu (uv)
src/tokenizer_lab/
  train.py              trening byte-level BPE (HF tokenizers)
  evaluate.py           pomiary: bajty/token, kara NFD, nieuzyte tokeny, wstrzykniecie...
  superbpe.py           trening dwuetapowy (baza BPE + superwordy), rodzina zagniezdzona 64k -> 128k
  gates.py              bramki techniczne: odwracalnosc, nieosiagalne tokeny, wstrzykniecie, NFD...
configs/special_tokens.json   propozycja 256 tokenow specjalnych (do decyzji zespolu)
lekcje/                 skrypty do nauki (BPE od zera, NFC vs NFD) + tekst przykladowy
docs/DZIENNIK.md        dziennik eksperymentow
docs/lekcje/            opisy lekcji
data/                   tylko manifest (bez danych w gicie), zob. data/README.md
tests/                  testy pytest
artifacts/              wyniki lokalne (ignorowane przez git)
```

## Jak uruchomic

Potrzebne: [uv](https://docs.astral.sh/uv/) i Python 3.11 lub nowszy.

```bash
uv sync                      # instaluje zaleznosci
uv sync --extra data         # dodatkowo biblioteka datasets (pobieranie korpusow)
uv run pytest -q             # testy

# Lekcja 1 (ok. 30 minut)
uv run python lekcje/01_bpe_od_zera.py
uv run python lekcje/01_nfc_nfd.py

# Trening malego tokenizera na tekscie przykladowym
uv run python -m tokenizer_lab.train \
    --input lekcje/tekst_przykladowy.txt \
    --vocab-size 400 --pretokenizer llama3 --output artifacts/maly-400

# Tokenizer z superwordami (SuperBPE) i bramki techniczne
uv run tokenizer-train-super --input "data/raw/train/*.txt" --base-vocab 49152 --total-vocab 65536 \
    --scope line --nfd-frac 0.2 --output artifacts/super-64k
uv run tokenizer-train-super --input "data/raw/train/*.txt" --total-vocab 131072 \
    --nest-from artifacts/super-64k --nfd-frac 0.2 --output artifacts/super-128k
uv run tokenizer-gates artifacts/super-64k/tokenizer.json --json-out artifacts/super-64k/gates.json
# dane z domena agentowa (probka 1-3, osobny katalog i klucz manifestu)
uv run --extra data tokenizer-fetch-data --train-sample-id 1 --train-mb 20 --with-agent

# Pomiary (ten sam plik jako zestaw testowy - tylko demonstracja!)
uv run python -m tokenizer_lab.evaluate \
    --tokenizer artifacts/maly-400/tokenizer.json \
    --test pl=lekcje/tekst_przykladowy.txt \
    --d-model 3072 --json-out artifacts/maly-400/wyniki.json
```

W prawdziwym badaniu `--input` to korpus z manifestu, a `--test` to osobne zestawy testowe.

## Zasady badania

1. **Kazdy eksperyment = konfiguracja, wynik, ograniczenia, wniosek.** Zapisane w
   `docs/DZIENNIK.md`. Wynik bez ograniczen nie jest wynikiem.
2. **Dane tylko przez manifest** (`repo_id`, `revision`, `sha256` plikow). Zadnych danych w gicie;
   ktokolwiek moze odtworzyc dokladnie ten sam korpus. Szczegoly: `data/README.md`.
3. **Zestawy testowe (np. FLORES) sa wylaczone z danych treningowych tokenizera.** Inaczej
   mierzylibysmy to, co tokenizer juz widzial.
4. **Progi zapisane przed pomiarem.** `PROGI.md` zamrazamy (commit) zanim uruchomimy pierwszy
   pomiar. Progow nie przesuwamy po zobaczeniu wynikow; jesli sie myli, piszemy nowa wersje
   i zaznaczamy to w dzienniku.
5. **Bez normalizacji w tokenizerze** - zapewnia odwracalnosc `decode(encode(x)) == x`.
   Normalizacja (np. do NFC) jest osobnym, jawnym krokiem przygotowania danych.
6. **Wnioski tylko tyle, na ile pozwala pomiar.** Dobra kompresja nie dowodzi lepszego modelu.

## Status

Szkielet. Pierwsze wyniki beda w `docs/DZIENNIK.md`. Licencja: MIT (zob. `LICENSE`).
