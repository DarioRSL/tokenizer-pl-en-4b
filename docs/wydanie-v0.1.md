# tokenizer-pl-en-4b v0.1 (pl-en-64k i pl-en-128k)

**In English.** Two byte-level BPE tokenizers for Polish, English, code and agent-style text, trained
for a ~4.2B-parameter Polish-English model: `pl-en-64k` (65,536 IDs) and `pl-en-128k` (131,072 IDs,
a nested extension: the 64k IDs are a strict prefix of the 128k IDs). Each directory is a standard
Hugging Face tokenizer (`tokenizer.json` plus config), loadable with
`AutoTokenizer.from_pretrained(<dir>)` or `tokenizers.Tokenizer.from_file(<dir>/tokenizer.json)`.
This is v0.1: compression and technical gates are measured, but no model has been trained with it yet.
Documentation is in Polish; the license is MIT (the tokenizer files and the repo code).

## 1. Co to jest

Dwa tokenizery BPE na poziomie bajtow (slownik zamieniajacy tekst na liczby dla modelu). Powstaly w
eksperymencie E-004 repo `tokenizer-pl-en-4b` (spolecznosc Fabryka AI) pod model ok. 4,2 mld parametrow
do polskiego, angielskiego, kodu i tekstow agentowych. To wersja 0.1: zmierzono kompresje i bramki
techniczne, ale nie trenowano jeszcze zadnego modelu z tym tokenizerem.

| katalog | rozmiar | pochodzenie w repo (poza gitem) |
|---|---|---|
| `pl-en-64k` | 65 536 ID | `artifacts/e004/tok/data1g64/` |
| `pl-en-128k` | 131 072 ID | `artifacts/e004/tok/nested128_1g/` (zagniezdzony na 64k) |

## 2. Struktura

- **Dwa etapy (SuperBPE, arXiv 2503.13423).** Etap 1: zwykle BPE na regexie bazy. Etap 2: dalsze scalenia
  ("superwordy") laczace kilka slow w jeden token, w obrebie jednej linii (bez nowej linii, wciec, cyfr i
  2+ spacji). Superwordy i zwykle tokeny leza w jednej liscie scalen; plik ma jeden pre-tokenizer.
- **Udzialy (z `config.json` treningu).** 64k: 256 bajtow + 48 896 scalen bazy + 16 128 superwordow
  (24,7% zwyklych tokenow) + 256 tokenow specjalnych = 65 536. 128k: te same 48 896 scalen bazy i 16 128
  superwordow z 64k, plus 65 536 dalszych superwordow (razem 81 664, czyli 63% zwyklych tokenow) i 256
  specjalnych = 131 072.
- **Zagniezdzenie.** 130 560 scalen 128k zaczyna sie od 65 024 scalen 64k (zmierzone: lista scalen 64k jest
  prefiksem listy 128k, wszystkie ID zwyklych tokenow 64k sa identyczne w 128k, te same ID tokenow
  specjalnych). Wynik: embeddingi 64k sa podzbiorem embeddingow 128k, bez przenumerowania.
- **Cyfry pojedynczo** (jedna cyfra = jeden token, `12345678` to 8 tokenow). Powod: arytmetyka modelu;
  koszt tej decyzji wzgledem grup po 3 to wg pomiaru E-004 ok. 3,3% kompresji (poza regula wyboru, bez
  testu na modelu).
- **NFD w danych, nie w pliku.** Tokenizer nie ma normalizera. Do treningu dopisano drugi raz w NFD 20%
  dokumentow PL, zeby tekst z innych systemow (rozlozone znaki diakrytyczne) nie byl kosztowny. Efekt: tekst
  PL w NFD ma 1,063x (64k) i 1,058x (128k) tokenow wzgledem NFC (bez tego zabiegu ok. 1,36x).
- **Regex `o200k-nl`** (etap 1): jak regex o200k z tiktoken (rozdziela wielkie i male litery, CamelCase),
  ale bez doklejania `\r\n` do interpunkcji (inaczej czesc tokenow bylaby nieosiagalna). W pliku
  `tokenizer.json` jest pre-tokenizer etapu 2 jako jeden `Split` z regexem
  `\p{N}|\s*[\r\n]+|[^\S\r\n]?[^\s\p{N}]+(?: [^\s\p{N}]+)*|\s+(?!\S)|\s+` plus `ByteLevel`.
  `llama.cpp` nie czyta regexu z pliku (ma wpisane presety), wiec uzycie w nim wymaga nowego presetu;
  zgodnosci silnika regexu z naszymi cechami (lookahead) nie sprawdzano.
- **Najdluzszy token: 32 B.** Brak tokenu "nieznany" (`unk`): kazdy bajt ma wlasny token.
- **Brak post-processora**: tokenizer sam nie dodaje `<|bos|>` ani `<|eot|>`.

### Tokeny specjalne (256 ID, `configs/special_tokens.json`)

Blok 65280-65535. W 64k to ostatnie 256 ID; **w 128k blok zostaje na tych samych ID 65280-65535, a
zwykle tokeny 128k maja ID 0-65279 i 65536-131071.** Wielkosc embeddingow w 128k to 131 072.

| ID | token | ID | token |
|---:|---|---:|---|
| 65280 | `<\|eot\|>` | 65290 | `<\|tool_call_start\|>` |
| 65281 | `<\|bos\|>` | 65291 | `<\|tool_call_end\|>` |
| 65282 | `<\|pad\|>` | 65292 | `<\|tool_result_start\|>` |
| 65283 | `<\|im_start\|>` | 65293 | `<\|tool_result_end\|>` |
| 65284 | `<\|im_end\|>` | 65294 | `<\|untrusted_start\|>` |
| 65285 | `<\|fim_prefix\|>` | 65295 | `<\|untrusted_end\|>` |
| 65286 | `<\|fim_middle\|>` | 65296 | `<\|fim_pad\|>` |
| 65287 | `<\|fim_suffix\|>` | 65297 | `<\|repo_name\|>` |
| 65288 | `<\|think_start\|>` | 65298 | `<\|file_sep\|>` |
| 65289 | `<\|think_end\|>` | 65299-65535 | `<\|reserved_0\|>` ... `<\|reserved_236\|>` |

Przypisanie w `tokenizer_config.json`: `bos_token` = `<|bos|>`, `eos_token` = `<|eot|>` (koniec tekstu),
`pad_token` = `<|pad|>`, `unk_token` = brak. **To propozycja zestawu nazw** (status w
`configs/special_tokens.json`: nierozstrzygnieta, do decyzji zespolu), a nie ustalony standard.
**Szablon czatu (`chat_template`) NIE jest zdefiniowany**: nie ma jeszcze decyzji zespolu o formacie
rozmowy i wywolan narzedzi, wiec nic nie wymyslono. `<|im_start|>` i spol. istnieja jako tokeny, ale
sposob ich uzycia trzeba dopiero ustalic.

**Bezpieczenstwo.** Domyslnie napis `<|eot|>` w tekscie wejsciowym jest kodowany jako token specjalny (tak
dziala kazdy tokenizer HF). Dla tekstu niezaufanego (z uzytkownika, z narzedzi, z internetu) uzywaj trybu
bezpiecznego: `tokenizers`: `tok.encode_special_tokens = True`; `transformers`:
`tok(text, split_special_tokens=True)`. Bramka c sprawdza ten tryb (zero trafien na 1538 tekstach).

## 3. Wyniki (tylko nasze pomiary)

Zrodlo: `docs/wyniki/e004-ablacje.md`, `docs/wyniki/porownanie-kandydatow.md`, `artifacts/e004/`. Miara:
**bajty na token (B/tok), im wiecej tym lepiej**, agregowane po wszystkich bajtach i tokenach zestawu; wynik
wazony (b) = profil `publiczne-rowne` (po 25% na grupe PL, EN, matematyka, kod; PL trzy zestawy po rowno).

| zestaw (zbior rozwojowy) | 64k B/tok | 128k B/tok |
|---|---:|---:|
| **wazony (b)** | **4,3476** | **4,7457** |
| PL: Dziennik Ustaw | 3,891 | 4,188 |
| PL: finepdfs-edu | 4,604 | 5,107 |
| PL: fineweb-2 (pozne shardy) | 4,891 | 5,479 |
| PL: Wolne Lektury | 4,099 | 4,493 |
| EN: fineweb-edu | 5,274 | 5,847 |
| matematyka: finemath | 3,814 | 4,125 |
| kod Python | 4,208 | 4,556 |
| agent_dev (poza wartoscia wazona) | 4,850 | 5,247 |

**128k wzgledem 64k:** wazone (b) +9,16% (95%: +9,09 do +9,23; parowany bootstrap po dokumentach, 2000
losowan). Wg zamrozonej reguly z `PROGI.md` (koszt embeddingow wzgledem zysku) 128k oplaca sie przy
kazdym d_model z zakresu 2560-4096 (dolny koniec przedzialu powyzej progu 6,2%). To argument kosztowy, a nie
dowod jakosci modelu. Zagniezdzenie nie kosztuje w sredniej wazonej (zagniezdzony 128k jest o +0,48% lepszy
od 128k trenowanego osobno), ale to polaczenie dwoch czynnikow (zagniezdzenie i wiecej superwordow, 63% zamiast
25%). W zagniezdzonym 128k polski wypada nieco gorzej niz w osobnym (-0,34% do -0,75% na zestawach PL), a
pozostale domeny lepiej.

**Zastrzezenie "przewaga wlasnego boiska".** Zbior rozwojowy to nasze 7 zestawow plus agent_dev. Dane
treningowe pochodza z tych samych rodzin zrodel (inne shardy; np. kod: `codeparrot-clean-train` do treningu,
`codeparrot-clean-valid` do testu), a zestawy byly ogladane w E-001..E-004. Zestaw agent_dev jest z tych samych
zrodel co dane agentowe treningu, wiec zawyza wynik. Dlatego te liczby opisuja nasz tokenizer, nie sluza do
wniosku, ze jest lepszy od jakiegokolwiek innego. Pomiar na nowym zbiorze koncowym (rozlacznym z danymi
treningowymi) jest zaplanowany (E-006) i nie jest tu zawarty.

### Bramki techniczne (`tokenizer-gates`, wynik: `gates.json` w katalogu)

| bramka | 64k | 128k |
|---|---|---|
| a. odwracalnosc (23 500 dok. testowych + fuzz 20 000) | OK, 0 bledow | OK, 0 bledow |
| b. tokeny nieosiagalne | 0 | 0 |
| c. wstrzykniecie tokenow specjalnych (tryb bezpieczny) | OK, 0 trafien | OK, 0 trafien |
| d. mnoznik NFD na PL (prog 1,10) | 1,063 | 1,058 |
| e. najdluzszy token | 32 B | 32 B |
| f. pre-tokenizer jako jeden regex | tak | tak |

Wynik z `src/tokenizer_lab/gates.py` w stanie roboczym z 2026-12-07 (definicja bramki b z kontekstem; kod
byl w trakcie zmian przez E-006, sha256 gates.py `ba255b48...`). Dodatkowo przy 64k: dwie budowy tego samego
przepisu daly ten sam sha256 `tokenizer.json` (determinizm potwierdzony na wariancie 300 MB `def64`;
dla samego `data1g64` powtorzenia budowy nie znaleziono).

### Predkosc (nasze pomiary, jedna maszyna wspoldzielona z innymi zadaniami)

27,55 MB tekstu (PL, EN, kod, agent), HF `tokenizers` 0.23.3, mediana:

| tokenizer | jeden watek, MB/s | `encode_batch`, 6 watkow, MB/s |
|---|---:|---:|
| pl-en-64k | 6,4 | 18,3 |
| pl-en-128k | 6,3 | 18,8 |

Wartosci bezwzgledne sa zanizone (obciazona maszyna); w tym rzedzie wielkosci tokenizacja nie jest waskim
gardlem ani treningu, ani inferencji. Rozmiar 128k vs 64k: ok. 2-4% wolniej, w granicach rozrzutu.

### Testy ladowania i round-trip (to wydanie)

`tokenizers.Tokenizer.from_file` oraz `transformers` 5.27.0 (`AutoTokenizer.from_pretrained(<katalog>)`, klasa
`TokenizersBackend`): oba katalogi laduja sie, `bos`=65281, `eos`=65280, `pad`=65282; round-trip na probkach
PL, EN, kod, wywolanie narzedzia, tekst z NFD i CRLF, CJK i emoji: zgodny. Szczegoly:
`testy_ladowania_tokenizers.json`, `testy_ladowania_transformers.txt`. Przykladowe liczby tokenow
(64k / 128k): zdanie PL (87 B) 27 / 24; angielski z liczbami (75 B) 31 / 30; kod Python (132 B) 30 / 29;
wywolanie narzedzia w stylu Hermes (93 B) 27 / 26 (`<tool_call>` to 4 zwykle tokeny, nie jeden).

## 4. Dane treningowe, licencje i atrybucja

Trening: probka 1 GB (`data/raw/train-2-1000-agent`, manifest: `data/manifest.json`, `train_samples` /
`2-1000-agent`). Mieszanka: PL 35% / EN 28% / kod 25% / agent 7% / matematyka 5%; w tym 20% dokumentow PL
dopisanych drugi raz w NFD. Rewizje przypiete (hash commitu zbioru na Hugging Face).

| zrodlo (rewizja) | rola | udzial w 1 GB | licencja wg manifestu |
|---|---|---:|---|
| `HuggingFaceFW/fineweb-2` pol_Latn (`af9c1333`) | PL web | ok. 183 MB | ODC-By 1.0 |
| `HuggingFaceFW/finepdfs-edu` pol_Latn (`9cfabe21`) | PL PDF | ok. 100 MB | ODC-By 1.0 |
| `SlayerLab/polish-dynaword`, Wikipedia (`cc80dd9a`) | PL encyklopedia | ok. 67 MB | CC-BY-SA 3.0 i/lub 4.0, per rekord |
| `HuggingFaceFW/fineweb-edu` sample/100BT (`87f09149`) | EN | ok. 280 MB | ODC-By 1.0 |
| `HuggingFaceTB/finemath` 4plus (`e92b25a6`) | matematyka | ok. 50 MB | ODC-By 1.0 |
| `codeparrot/codeparrot-clean-train` (`f4f42bf1`) | kod Python | ok. 250 MB | karta zbioru bez licencji; licencja per plik (repo GitHub) |
| `glaiveai/glaive-function-calling-v2` (`8862406f`, konwersja parquet) | agent | ok. 35 MB | Apache-2.0 |
| `nebius/SWE-agent-trajectories` (`68195a14`) | agent | ok. 35 MB | CC-BY-4.0 |

Zbior testowy i rozwojowy (nie wchodzi do treningu, uzyty tylko do pomiaru): m.in. Wolne Lektury i Dziennik
Ustaw (`polish-dynaword`; domena publiczna, LAL 1.3, CC-BY-SA per rekord), pozostale z tych samych
rodzin co trening, inne pliki. Zbiory FineWeb, FinePDFs i FineMath wyprowadzono z Common Crawl; warunki
Common Crawl w manifescie oznaczono jako "do sprawdzenia".

**Co dane daja do tokenizera.** Tokenizer to lista fragmentow tekstu (do 32 bajtow) i regul scalania wyuczona statystycznie z
korpusu; nie zawiera dokumentow treningowych. Nie jest to jednak zbadane prawnie: ponizsza lista to
warunki zrodel, nie opinia prawna.

**Atrybucja i uznanie warunkow (zalecane w stopce wydania):**
- ODC-By 1.0: FineWeb-2, FinePDFs-Edu, FineWeb-Edu, FineMath (Hugging Face, na bazie Common Crawl) - wymaga
  wskazania zrodla i licencji.
- CC-BY-SA 3.0 / 4.0: tekst Wikipedii PL w `polish-dynaword` (autorzy Wikipedii, licencja per rekord) -
  wymaga wskazania zrodla; "share alike" dotyczy utworow zaleznych, a to, czy statystyczny tokenizer nim jest,
  nie jest rozstrzygniete (patrz problemy).
- CC-BY-4.0: `nebius/SWE-agent-trajectories` (Nebius) - wymaga wskazania zrodla.
- Apache-2.0: `glaiveai/glaive-function-calling-v2` (Glaive AI) - wymaga zachowania uznania autorstwa i
  noty licencyjnej, jesli traktowac wyniki jako pochodne.
- Kod z `codeparrot-clean-train`: pliki z repozytoriow GitHub o licencjach MIT, Apache-2.0, BSD, GPL-2/3,
  AGPL-3, LGPL, MPL, ISC, Unlicense, CC0, EPL, Artistic. Rozklad w probce 300 MB (manifest, `sources`,
  `license_tally`, 9 548 plikow): Apache-2.0 2137, GPL-3.0 1735, MIT 1665, BSD-3 1555, GPL-2.0 905, AGPL-3.0 863,
  LGPL-3.0 148, BSD-2 144, MPL-2.0 137, LGPL-2.1 128, pozostale ponizej 100. Dla probki 1 GB rozkladu nie liczono.

## 5. Ograniczenia

- **Brak testu na modelu.** Kompresja to koszt, nie jakosc; korelacja kompresji z wynikiem modelu w pomiarze
  zespolu wyniosla rho = 0,16. Test na malych modelach (E-005, BPB) trwa i nie ma wyniku.
- **Brak pomiaru na zbiorze koncowym** (E-006 w toku); liczby w sekcji 3 to zbior rozwojowy z zastrzezeniem
  "wlasnego boiska".
- **Jedna probka treningowa i jedno ziarno**; przedzialy ufnosci obejmuja tylko losowanie dokumentow testowych.
- **Brak notacji specjalistycznych** poza tym, co jest w FineMath (LaTeX z sieci); brak chemii, nut, jezykow
  innych niz PL/EN (CJK i emoji dzialaja bajtowo, ale slabo skompresowane), brak jezykow programowania poza
  Pythonem w danych treningowych kodu.
- **Cyfry pojedynczo i `\n` osobno od wciecia** - wybor projektowy; alternatywy (grupy po 3 cyfry, `\n` z wcieciem) daja
  +3,3% i +1,8% kompresji w E-004, ale wymagaja testu na modelu.
- **`<tool_call>` to 4 zwykle tokeny**, nie jeden: dane agentowe (glaive, SWE-agent) nie zawieraly tego
  znacznika.
- **Brak szablonu czatu**, zestaw tokenow specjalnych to propozycja.
- **128k:** blok tokenow specjalnych jest w srodku przestrzeni ID (65280-65535), nie na koncu.
- **Granica promptu:** w E-004 (po poprawce metryki w E-006) kodowanie prefiksu i reszty osobno rozni sie od
  kodowania calosci w czesci dokumentow tam, gdzie superword przechodzi przez granice; wplyw na model nie byl
  badany.
- Slownik zawiera kilka publicznych nazw uzytkownikow GitHub i adres `github.com/...` z komentarzy w kodzie
  (m.in. `@tiangolo`, `@samuelcolvin`, `@zulip`) oraz nazwe firmy z naglowka licencyjnego; adresy e-mail w
  slowniku to wylacznie przyklady (`email@example.com`).

## 6. Jak zaladowac

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("pl-en-64k")      # albo "pl-en-128k"
ids = tok("Zażółć gęślą jaźń.")["input_ids"]
text = tok.decode(ids)

# tekst niezaufany: nie parsuj <|...|> jako tokenow specjalnych
ids = tok(untrusted_text, split_special_tokens=True)["input_ids"]
```

```python
from tokenizers import Tokenizer
t = Tokenizer.from_file("pl-en-64k/tokenizer.json")
t.encode_special_tokens = True        # tryb bezpieczny
ids = t.encode("tekst").ids
```

`bos`/`eos` nie sa dodawane automatycznie; dodaj `tok.bos_token_id` i `tok.eos_token_id` w kodzie treningu.

## 7. Jak odtworzyc (repo `tokenizer-pl-en-4b`)

```bash
uv sync --extra data
# dane (probka 2, 1 GB z agentem); procedura i sumy w data/manifest.json
uv run --extra data tokenizer-fetch-data --train-sample-id 2 --train-mb 1000 --with-agent
uv run tokenizer-fetch-data --verify
# 64k (artifacts/e004/variants.sh, wariant data1g64)
uv run tokenizer-train-super --input "data/raw/train-2-1000-agent/*.txt" --output artifacts/e004/tok/data1g64 \
  --base-vocab 49152 --total-vocab 65536 --scope line --digits single --pretokenizer o200k-nl \
  --nfd-frac 0.2 --stage2-sample-every 1
# 128k zagniezdzony na 64k (wariant nested128_1g)
uv run tokenizer-train-super --input "data/raw/train-2-1000-agent/*.txt" --output artifacts/e004/tok/nested128_1g \
  --total-vocab 131072 --nfd-frac 0.2 --stage2-sample-every 1 --nest-from artifacts/e004/tok/data1g64
# bramki
uv run tokenizer-gates artifacts/e004/tok/data1g64/tokenizer.json --json-out gates.json
```

Trening 64k na 1 GB trwal ok. 38 min i ok. 20,5 GB RAM (maszyna obciazona, wartosc gorna). Komendy
`--train-sample-id 2` odpowiadaja wpisowi manifestu `2-1000-agent`; dokladne argumenty pobrania sa w
`artifacts/e004/fetch_2-1000-agent.log` (poza gitem).

## 8. Sumy kontrolne (sha256 `tokenizer.json`)

| plik | sha256 |
|---|---|
| `pl-en-64k/tokenizer.json` | `7681a7653971016f3d69d9b55c447d49974f0bd74550fd052725745eb4fd1653` |
| `pl-en-128k/tokenizer.json` | `d688692edff457a7bb672f44fc7310f5aa29c948d547bf15cd20ad6c0fcb31c3` |

Pelne sumy w pliku `SHA256SUMS` w katalogu wydania (`shasum -a 256 -c SHA256SUMS`).

## 9. Licencja wydania

Pliki tokenizera i kod repo: MIT (`LICENSE`). Warunki zrodel danych: sekcja 4.
