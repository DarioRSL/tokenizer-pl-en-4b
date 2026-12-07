# Porownanie kandydatow: v8, Ania tok64k, pOnczek i nasz tokenizer (2026-12-07)

Zrodlo cudzych plikow: klon https://github.com/slayerlabs/tokenizer (HEAD `9394fec`, bez licencji, nic nie kopiowane do tego repo; skrot `K/` = `/private/tmp/claude-501/s/549350508815/scratchpad/slayer-tokenizer`). Nasze pliki: `artifacts/e004/tok/data1g64` (64k) i `artifacts/e004/tok/nested128_1g` (128k zagniezdzony). Wszystkie pomiary: `artifacts/predkosc/` (skrypty i surowe wyniki). Krytyke cudzych prac formulujemy jako pytania; "zmierzone" = wlasny pomiar na plikach `tokenizer.json`, "plik:linia" = odczyt ze zrodla.

## Sekcja 1. Tabela roznic

Skroty zrodel: v8 = `K/Arek/Slayer/slayer-v8-64k/` (README, `code/`), Ania = `K/Ania/tok64k/` (README, `code/train.py`, `code/out/*_manifest.json`), pOn = `K/Aleksander O/pOnczek/` (README, `code/`), nasz = `artifacts/e004/tok/data1g64/config.json` i `docs/projekt-tokenizera.md`.

| cecha | v8 (Arek, 64k) | Ania tok64k | pOnczek 64k | nasz data1g64 |
|---|---|---|---|---|
| algorytm i etapy | 2 etapy: baza 57 088 pozycji (w tym 256 bajtow) + 8 192 superwordow + 256 specjalnych (`manifests/v9d_manifest.json`: `superwords` 8192; README:5) | 2 etapy: 48 640 scalen bazy + 16 384 superwordow + 256 (`code/out/cleanl16_manifest.json`; wspolny prefiks 48 640 scalen z 128k: zmierzone) | 2 etapy: 42 752 bazy + 22 528 superwordow + 256 (README:5; prefiks 42 496 scalen wspolny z 96k: zmierzone) | 2 etapy: 48 896 scalen bazy + 16 128 superwordow + 256 (`config.json`: `n_base_merges`, `n_stage2_merges_done`) |
| implementacja treningu | baza: `rustbpe` (`code/v8_build.py:248-249`), etap 2: HF `BpeTrainer` (`code/v9_build.py:113`), etap 2 widzi co 6. dokument i max 6 symboli (`v9_build.py:27-28`) | HF `BpeTrainer` w obu etapach (`code/train.py:174, 213`), max 32 B (`:325`), max 6 symboli (`:327`), co 4. dokument (`:328`) | HF `BpeTrainer` w obu etapach (`code/run_public_and_scale.py:115, 168`), max 48 B, max 8 symboli (`:100`), co 4. dokument (`:139`) | wlasny kod od zera (`src/tokenizer_lab/superbpe.py:1-30`), etap 2 widzi KAZDY dokument 1 GB, max 32 B, filtr osiagalnosci (`config.json`: `stage2_sample_every` 1, `reach_filter` true, `banned_unreachable` 7) |
| regex pre-tokenizera w pliku (pojedynczy Split + ByteLevel; zmierzone: bramka f = tak dla wszystkich) | 8 alternatyw, 347 znakow: najpierw "ciag do 4 slow ze spacjami" `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+(?: [\p{L}\p{M}]+){0,3}`, potem galezie o200k (rozdzial wielkich/malych liter), `\p{N}{1,3}`, ` ?[^\s\p{L}\p{N}]{1,8}[\r\n/]{0,3}`, `\s*[\r\n]+`, biale znaki do 32 (`tokenizer.json`, `v9_build.py:42`) | `[^\S\r\n]{0,16}[\r\n]{1,16}\|\p{N}\|(?:[^\s\p{N}]+\| (?=[^\s\p{N}]))+\|[^\S\r\n]{1,16}(?!\S)\|[^\S\r\n]{1,16}` (5 alt., 104 zn.; `train.py:78`) | `[\r\n]\|(?:\S+\| (?=\S))+\|[^\S\r\n]{1,16}` (3 alt., 39 zn.; `run_public_and_scale.py:107`) | `\p{N}\|\s*[\r\n]+\|[^\S\r\n]?[^\s\p{N}]+(?: [^\s\p{N}]+)*\|\s+(?!\S)\|\s+` (5 alt., 69 zn.; `config.json`: `wide_pattern`) |
| zakres superwordow | tylko slowa (litery) rozdzielone pojedynczymi spacjami, do 4 slow; nie przez interpunkcje, cyfry, kod (README:84-85; regex j.w.) | cala linia z interpunkcja i pojedynczymi spacjami, NIE przez cyfry, nowa linie, wciecie (`train.py:77-78`) | cala linia: dowolne znaki niebiale rozdzielone pojedynczymi spacjami, PRZEZ cyfry (`run_public_and_scale.py:107`; w pliku regex bez zadnej galezi cyfr) | cala linia z interpunkcja, NIE przez cyfry, nowa linie, wciecie (`superbpe.py:15-17`) |
| liczba superwordow (udzial w 65 280 zwyklych tokenow) | 8 192 (12,5%) | 16 384 (25,1%) | 22 528 (34,5%) | 16 128 (24,7%) |
| tokeny z wewnetrzna spacja (zmierzone, `sondy.json`) | 7 586 | 9 925 | 11 740 | 12 189 |
| cyfry przy kodowaniu (zmierzone, `sondy.json`) | grupy do 3 z lewej: `12345678` -> `123`,`456`,`78` (3 tok.); `Cena 1234` -> 4 tok. | pojedynczo: `12345678` -> 8 tok.; `Cena 1234` -> 6 tok. | w regexie brak reguly cyfr, cyfry w superwordach: `12345678` -> `123456`,`78` (2 tok.); `Cena 1234` -> `Cena`,` 1234` (2 tok.); `Cena: 1234` -> `Cena`,`: 12`,`34` (3 tok.); README:52 deklaruje grupy od prawej, ale kodowanie jest wynikiem scalen, nie regexu | pojedynczo: 8 tok.; `Cena: 1234` -> 7 tok.; `Cena 1234` -> 6 tok. |
| nowa linia i wciecie (zmierzone na `def f():\n    return 1\n`) | interpunkcja sklejona z `\n` (`():\n`), 8 tok.; 593 tokeny z `\n` plus znak niebialy (zmierzone) | `\n` osobno, 9 tok.; 0 takich tokenow | `\n` osobno, wciecie 4 spacji w jednym tokenie, `return 1` w superwordzie, 7 tok.; kazdy `\n` osobno, wiec `a\n\n\n\nb` = 6 tok. (v8, Ania, nasz: 3) | `\n` osobno, 9 tok.; 0 tokenow z `\n` plus znak niebialy |
| CamelCase `getUserName` | 3 tok. (`get`,`User`,`Name`); regex finalny nie dzieli, dzielily scalenia bazy trenowanej na regexie o200k (`v8_build.py:26`) | 3 tok.; baza trenowana na regexie z rozdzialem wielkich/malych (`train.py:73`) | 3 tok. (128k: `getUser`,`Name`); baza bez rozdzialu wielkich/malych (`run_public_and_scale.py:106`), tokenow z przejsciem mala->duza: 605 (v8 220, Ania 182, nasz 194; zmierzone) | 3 tok.; baza o200k-nl (`config.json`: `base_pattern`) |
| normalizer, NFD | brak; 20% dok. PL dodane w NFD (`v8_build.py:17`); kara NFD x1,0645 (zmierzone) | brak; 20% PL w NFD (`out/cleanl16_manifest.json`: `nfd_frac`); x1,0647 | brak; 20% w NFD (README:43; `run_public_and_scale.py:123`); x1,0685 | brak; 20% w NFD (`config.json`: `nfd_frac`); x1,0630 |
| najdluzszy token (B, zmierzone) | 41 | 32 | 48 | 32 |
| tokeny nieosiagalne (bramka b, nowa definicja z kontekstem, zmierzone, `gates/`) | **73** (z wlasnych bajtow 75, w kontekscie 2): ` I'`, ` don't`, ` I'm`, `n't`; bramka PORAZKA | 0 | 0 z tekstu, ale 83 nieosiagalne z wlasnych bajtow i osiagalne tylko w kontekscie (tokeny konczace sie spacja, np. `, `, `: `, bo regex nie bierze spacji koncowej) | 0 (0 z wlasnych bajtow) |
| tokeny specjalne | 256 ID 65280-65535, wszystkie `special`; 16 nazw (`<\|im_start\|>`, `<\|tool_call_start\|>` itd.) + 240 `reserved` | te same ID i 16 nazw + `<\|fim_pad\|>`, `<\|repo_name\|>`, `<\|file_sep\|>` | jak Ania (rezerwy numerowane od 19) | jak Ania |
| `<tool_call>` i wywolanie Hermes (zmierzone; przyklad `<tool_call>\n{"name": "get_weather", "arguments": {"city": "Krakow", "days": 3}}\n</tool_call>`) | zwykly tekst, 4 tok.; przyklad 32 tok. | **zwykly token** (nie special), 1 tok.; przyklad 18 tok. (128k: 16) | 4 tok.; przyklad 21 tok. (128k: 20) | 4 tok.; przyklad 27 tok. (nested 128k: 26) |
| rodzina rozmiarow, zagniezdzenie (zmierzone) | tylko 64k | 64k/128k/160k/200k; NIE zagniezdzone: wspolne tylko 48 640 scalen bazy, 16 384 ID superwordow rozni sie w 128k | 64k/96k/128k; NIE zagniezdzone: ID specjalnych 65280/98048/130816, wspolna tylko baza (42 496 scalen 64k->96k, 65 024 scalen 96k->128k) | 64k jest prefiksem 128k: 65 024 scalen wspolnych, 0 tokenow o innym ID, te same ID specjalnych |
| dane treningowe | ok. 2,4 GB plikow: PL 701 MB, EN 661 MB, kod 541 MB, matematyka 102 MB, agent 370 MB (`manifests/v8_manifest.json`); mieszanie dokument po dokumencie (`v8_build.py:222-240`); agent: Glaive, SWE-Gym, Nemotron-Agentic, CommitPackFT; licencje podane w README | 2,5 GB: PL 40 / EN 20 / kod 25 / math 4 / agent 11 (`train.py` arg `--mix`); agent w wiekszosci w formacie Hermes/Qwen (README:71-73); 262 383 dok. agenta (`corpus/manifest.json`) | ok. 1,05 GB (README:54): kod 32% (the-stack-smol-xl), PL 30% (+20% NFD), EN 22%, agent i struktury 16% (APIGen, Nemotron, syntetyk YAML/TOML/XML/JSON-RPC) | 1 GB: PL 35 / EN 28 / kod 25 / agent 7 / math 5 (`data/manifest.json`: `train_samples` 2-1000-agent); agent: Glaive + SWE-agent, 0 wystapien `<tool_call>` (`docs/projekt-tokenizera.md:122`) |
| rewizje zrodel | przypiete (rewizje HF w manifestach); dla kodu i matematyki czesc to ruchome referencje (`main`, `refs/convert/parquet`) | przypiete, sha256 (`corpus/manifest.json`) | brak rewizji w manifescie i w `build_corpus.py` (grep `revision`: 0 trafien); README podaje Wikipedie PL, ale `results/corpus_manifest.json` jej nie zawiera | przypiete rewizje i sha256 (`data/manifest.json`) |
| dekontaminacja | skan 13-gramow, 5 dok. wycietych (`manifests/v8_exclude.json`: 1 192 zakazane n-gramy) | skan 13-gramow (`corpus/excluded.json`: `ngram` 13) | brak skryptu i raportu (grep `dedup`, `decontam` w `code/`: 0 trafien); README:26 deklaruje "osobne shardy" | rozlacznosc: 0 wspolnych sha256 tekstu i identyfikatorow z testem (`data/manifest.json`: `disjointness_from_test`) |
| ewaluacja autora | 10 plikow wlasnych, pojedyncze liczby, bez przedzialow; README:17 mowi, ze testow nie czytano, ale `v8_build.py:100-101` odrzucono zrodlo (Toucan) po wyniku na odlozonych plikach | `bench` (14 plikow, strojenie) i `bench2` (9 plikow, "nieogladany"), srednie niewazone po plikach, bez przedzialow; commity `ce91914`, `c196bb9`: kandydat zmieniony po zbudowaniu bench2 (wg wczesniejszego przegladu) | OOD: FineWeb-2 PL `001_00000`, FineWeb-Edu `001_00000`, kod i sesje agenta z prywatnego repo `slayer1b` (sciezki `D:\Itinere\...`, `eval_harness.py:46-68`), syntetyczne struktury powtorzone 15 razy (`:144`); nieodtwarzalne dla innych; te same zbiory sluza porownaniu wariantow i raportowi (`results/x2_results.json`, `ablation_results.json`); szard PL `001_00000` zawiera pliki treningowe v8 (`v9base56c_manifest.json`, grupy wierszy od 0) i Ani (`corpus/manifest.json:257`) | 7 zestawow wazonych + agent_dev, przedzial 95% parowanym bootstrapem, regula zamrozona przed treningiem (`projekt-tokenizera.md:47-57`); zbior rozwojowy ogladany w E-001..E-004; zbior koncowy dopiero planowany |
| B/tok na naszym zbiorze rozwojowym (zmierzone, `bpt_domeny.json`) | patrz nizej | patrz nizej | patrz nizej | patrz nizej |

### B/tok na naszym zbiorze rozwojowym (pooled bajty / tokeny, 7 zestawow z waga + agent_dev poza regula)

Zrodlo: `artifacts/e004/pd_a.csv`, `pd_d.csv`, `pd_e.csv` (v8, Ania, nasze) oraz `artifacts/predkosc/pd_pon.csv` (pOnczek, `tokenizer-eval --per-doc-csv`, skrypt `eval_pon.sh`); agregat (b) = profil `publiczne-rowne`, `bpt.py`.

| tokenizer | agent_dev | kod | EN | math | PL Dziennik Ustaw | PL finepdfs | PL fineweb2 | PL Wolne Lektury | (b) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| slayer-v8 64k | 4,351 | 3,974 | 5,113 | 3,843 | 4,150 | 4,432 | 4,790 | 3,986 | 4,2601 |
| Ania 64K | 4,174 | 3,909 | 5,121 | 3,776 | 3,905 | 4,580 | 4,986 | 4,153 | 4,2333 |
| pOnczek 64k | 4,368 | 4,100 | 5,389 | 3,914 | 4,352 | 4,519 | 4,879 | 3,887 | 4,3797 |
| nasz data1g64 | 4,850 | 4,208 | 5,274 | 3,814 | 3,891 | 4,604 | 4,891 | 4,099 | 4,3476 |
| Ania 128K | 4,421 | 4,165 | 5,641 | 4,042 | 4,201 | 5,081 | 5,605 | 4,584 | 4,5837 |
| pOnczek 96k | 4,566 | 4,281 | 5,746 | 4,099 | 4,638 | 4,856 | 5,290 | 4,138 | 4,6259 |
| pOnczek 128k | 4,718 | 4,403 | 5,990 | 4,239 | 4,828 | 5,086 | 5,572 | 4,301 | 4,7969 |
| nasz nested128_1g | 5,247 | 4,556 | 5,847 | 4,125 | 4,188 | 5,107 | 5,479 | 4,493 | 4,7457 |

Liczby v8, Ani i nasze zgadzaja sie z `artifacts/e004/step_ref64.md` i `step_ref128*.md`. Przedzialy 95% (parowany bootstrap, 2000 losowan, `ci.py`, `ci.json`), zmiana (b) wzgledem naszego:
- pOnczek 64k: **+0,74% [+0,43; +1,03]**; per domena: Dziennik Ustaw +11,9%, math +2,6%, EN +2,2%, fineweb2 -0,3%, finepdfs -1,9%, kod -2,6%, Wolne Lektury -5,2%, agent_dev -9,9%.
- pOnczek 128k wzgledem nested128_1g: **+1,08% [+0,75; +1,40]**; Dziennik Ustaw +15,3%, EN +2,4%, kod -3,4%, Wolne Lektury -4,3%, agent_dev -10,1%.
- Wedlug reguly z `projekt-tokenizera.md:50-52` (zadna domena z waga nie moze stracic wiecej niz 2%) pOnczek bylby odrzucony: traci kod (-2,6%) i Wolne Lektury (-5,2%). Tabele traktujemy informacyjnie: zbior rozwojowy jest dla nas "te same rodziny zrodel co trening", a zaleznosci pOnczka od naszego zbioru nie sprawdzono.

## Najwazniejsze roznice (wnioski z tabeli)

1. **Cyfry w superwordach (pOnczek) to jedyna roznica, ktora daje duzy zysk z kompresji.** Dziennik Ustaw +11,9% wzgledem naszego (u Ani cyfry to 21% tokenow tego zbioru, wg jej README). Koszt: liczby nie sa juz cieciem po cyfrze (`12345678` -> 2 tokeny), a w prerejestracji (`projekt-tokenizera.md`, sekcja 8) kladziemy arytmetyke wyzej niz kompresje liczb. README pOnczka deklaruje grupy od prawej, ale w pliku regex nie ma reguly cyfr (zmierzone: `123456`,`78`), wiec deklaracja nie opisuje kodowania.
2. **Zakres superwordow: v8 tylko slowa (12,5% slownika), Ania i my linia bez cyfr (25%), pOnczek cala linia razem z cyframi (34,5%).** Wiecej superwordow = wyzszy B/tok na PL, EN, math, ale nizszy na Wolnych Lekturach i w kodzie (pOnczek -5,2% i -2,6% wzgledem naszego).
3. **Hermes `<tool_call>`: tylko Ania ma go jako jeden zwykly token** (wywolanie 18 tok. wobec 21-32 u pozostalych). Ma to wplyw na koszt agenta, nie na jakosc modelu; ta os jest u nas zarejestrowana (`projekt-tokenizera.md:111-126`), jeszcze nie wytrenowana.
4. **Bramka "tokeny nieosiagalne": v8 ma 73** (apostrofy angielskie, regex trzyma ` I'm` w jednym kawalku), pozostali 0. pOnczek ma 83 tokeny osiagalne tylko w kontekscie (konczace sie spacja); to nie jest porazka, ale zmarnowana pojemnosc, gdy po takim tokenie rzadko stoi litera.
5. **Nowa linia:** v8 skleja interpunkcje z `\n` (593 tokeny), pozostali nie; pOnczek traktuje kazdy `\n` osobno (`\n\n\n\n` = 4 tokeny), co kosztuje na tekscie z pustymi liniami, ale daje czyste wciecia.
6. **Rodzina rozmiarow zagniezdzona tylko u nas:** Ania i pOnczek nie dziela ID superwordow miedzy rozmiarami (zmierzone), wiec zamiana 64k->128k wymaga nowych embeddingow dla tych tokenow; u nas 64k jest prefiksem 128k (0 ID rozbieznych).
7. **Dane i ewaluacja:** pOnczek ma najmniej dokumentacji dowodowej (brak rewizji, brak dekontaminacji, prywatne pliki testowe, szard PL "OOD" zawiera dane treningowe v8 i Ani). v8 i Ania maja manifesty z rewizjami. U nas przedzialy ufnosci i zamrozona regula, ale mniejsze dane (1 GB) i zbior rozwojowy z tych samych rodzin zrodel co trening.
8. **Pytania do autorow (nie zarzuty):** czy pOnczek mierzyl arytmetyke z cyframi w superwordach? Czy v8 ma swiadomosc 73 tokenow nieosiagalnych? Czy tok64k trzyma `<tool_call>` jako zwykly token z powodu szablonu Qwen/Hermes?

---

## Sekcja 2. Predkosc tokenizacji i jej przyczyny

### 2.1. Metoda

- Narzedzie: HF `tokenizers` 0.23.3, kazdy `tokenizer.json` ladowany z pliku, `encode_special_tokens=True`.
- Tekst (`bench.py`, `bench_data.py`): pierwsze dokumenty z `data/raw/test/pl_fineweb2_late.jsonl` (8,00 MB), `en_fineweb_edu` (8,05 MB), `code_python` (8,00 MB) i caly `data/raw/dev/agent_dev.jsonl` (3,50 MB), razem **27,55 MB**. Agent ma tylko 3,5 MB (nie 7,5), wiec zbior nie jest rowny po domenach; podajemy wyniki per domena i dla calosci (dominuja PL, EN, kod).
- Rozgrzewka: raz na tokenizer 2 MB innego tekstu (Wolne Lektury, FineMath, kod z dalszych dokumentow); agent bez rozgrzewki (za malo dokumentow).
- Tryby: (a) jeden watek (`RAYON_NUM_THREADS=1`), `encode` po dokumencie; (b) `encode_batch`, 6 watkow rayon.
- Kolejnosc round-robin: w kazdym powtorzeniu kazdy tokenizer po kolei; (a) 5 powtorzen, (b) 3 powtorzenia. Mediana, rozrzut, wzgledem o200k = mediana ilorazow liczonych w obrebie tego samego powtorzenia.
- Obciazenie maszyny (inne sesje trenowaly rownolegle, E-006 nie ruszane): `uptime` przed pomiarem (a): load 5,1/6,2/6,8; w trakcie 4,3 do 8,4; po (b): load 13 do 16. Pierwszy przebieg (b) (`bench_batch.json`) zepsul sie: load rosl od 13 do 176, rozrzut 4 do 25 MB/s; **odrzucony**, zostawiony tylko jako artefakt. Drugi (`bench_batch2.json`) przy load 13 do 16.

### 2.2. Wyniki (MB/s, mediana, cale 27,55 MB; w nawiasie wzgledem o200k)

| tokenizer | jeden watek | rozrzut (min-max) | per domena PL / EN / kod / agent | `encode_batch`, 6 watkow |
|---|---:|---|---|---:|
| v8 | 4,7 (0,99) | 4,2-4,9 | 5,5 / 5,1 / 4,1 / 4,4 | 12,8 (1,14) |
| Ania 64K | 6,1 (1,26) | 4,5-6,2 | 6,6 / 6,8 / 5,4 / 5,5 | 17,8 (1,55) |
| Ania 128K | 5,9 (1,25) | 4,6-6,3 | 6,6 / 6,6 / 5,4 / 5,5 | 17,6 (1,51) |
| pOnczek 64k | **6,8 (1,39)** | 6,6-6,9 | 7,3 / 7,5 / 6,0 / 6,5 | 17,7 (1,61) |
| pOnczek 96k | 6,5 (1,36) | 6,3-6,7 | 6,9 / 7,1 / 5,8 / 6,3 | 20,7 (1,83) |
| pOnczek 128k | 6,6 (1,37) | 6,4-6,8 | 6,9 / 7,2 / 6,0 / 6,3 | 19,5 (1,73) |
| nasz 64k | 6,4 (1,30) | 6,0-6,5 | 7,1 / 7,2 / 5,5 / 5,9 | 18,3 (1,57) |
| nasz 128k zagniezdzony | 6,3 (1,27) | 5,9-6,3 | 6,9 / 7,1 / 5,4 / 5,7 | 18,8 (1,63) |
| o200k (gpt-oss) | 4,8 (1,00) | 4,5-5,0 | 4,5 / 5,2 / 4,9 / 5,0 | 11,6 (1,00) |
| Qwen3 | 3,5 (0,72) | 3,4-3,6 | 3,8 / 3,5 / 3,3 / 3,3 | 9,5 (0,81) |

Surowe: `bench_single.json`, `bench_batch2.json`; zestawienie `analiza.py single` i `analiza.py batch 2`. Wnioski ilosciowe: w jednym watku pOnczek jest najszybszy (1,45x v8, 1,11x Ania, 1,06x nasz), v8 najwolniejszy sposrod czterech (nasz jest 1,36x szybszy od v8). Rozmiar 128k vs 64k: o 2 do 4% wolniej, w granicach rozrzutu. Tryb wielowatkowy daje tylko 2,6 do 3x przy 6 watkach i obciazonej maszynie; kolejnosc kandydatow ta sama poza pOnczkiem 96k/128k, ktory w batchu wychodzi szybciej niz 64k (rozrzut pomiaru, nie wniosek).

### 2.3. Przyczyny

Struktura pre-tokenizacji na tym samym tekscie (`struct_stats.py`, `struct_stats.json`; pre-tokeny z `pre_tokenize_str`, jeden znak = jeden bajt):

| tokenizer | pre-tokenow na MB | srednia dlugosc pre-tokenu [B] | najdluzszy [B] | bajty w pre-tokenach > 64 B | unikalnych pre-tokenow [%] | tokenow na pre-token | tokenow na MB | regex: alternatyw / znakow |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| v8 | 122 457 | 8,2 | 235 | 0,0% | 23,8 | 1,8 | 220 232 | 8 / 347 |
| Ania (64K=128K) | 53 823 | 18,6 | 6 109 | 62,3% | 17,4 | 4,1 (128k: 3,8) | 220 080 | 5 / 104 |
| pOnczek (64/96/128k) | 34 612 | 28,9 | 26 831 | 67,3% | 23,3 | 6,2 (128k: 5,6) | 213 517 | 3 / 39 |
| nasz (64k=128k) | 52 850 | 18,9 | 6 109 | 62,3% | 17,7 | 4,0 (128k: 3,6) | 209 894 | 5 / 69 |
| o200k | 196 339 | 5,1 | 235 | 0,2% | 5,3 | 1,26 | 246 923 | 7 / 274 |
| Qwen3 | 199 494 | 5,0 | 235 | 0,2% | 5,4 | 1,31 | 260 589 | 7 / 110 |

Kontrole zachowujace wynik (`kontrole.py`, `kontrole.json`, jeden watek, 12,0 MB, 5 powtorzen, round-robin; maszyna mocno obciazona inna praca, load 9 do 42, wiec wartosci bezwzgledne nizsze, patrz tylko stosunki; te same `vocab` i `merges` zbudowane od nowa w `models.BPE`, asercja identycznych ID na 300 dokumentach przeszla):

| tokenizer | cache domyslny (MB/s) | pojemnosc 0: stosunek | pojemnosc 10 mln: stosunek | pre-tokenizer + model bez scalen (WordLevel) (MB/s) | udzial scalen i budowy wyniku w czasie |
|---|---:|---:|---:|---:|---:|
| v8 | 3,8 | 1,02 | 1,28 | 6,2 | 39% |
| Ania 64K | 5,1 | 1,00 | 1,12 | 9,2 | 45% |
| pOnczek 64k | 5,7 | 0,98 | 1,17 | 12,2 | 53% |
| nasz 64k | 5,0 | 0,95 | 1,20 | 10,3 | 51% |
| o200k | 3,9 | 1,01 | 1,06 | 4,6 | 17% |
| Qwen3 | 2,7 | 1,10 | 1,41 | 4,4 | 39% |

Co z tego wynika (wspolne tlo: korelacje w `korelacja.json`, 10 tokenizerow, 8 z rodziny Slayer):

1. **Najsilniejszy czynnik: liczba pre-tokenow na MB.** Czas na MB w jednym watku koreluje z liczba pre-tokenow na MB: r = 0,98 wsrod 8 tokenizerow rodziny Slayer (v8, Ania x2, pOnczek x3, nasz x2), r = 0,90 razem z o200k i Qwen3; z liczba wynikowych tokenow tylko r = 0,49 (8 Slayer). Sam pre-tokenizer z trywialnym modelem koreluje z liczba pre-tokenow r = 1,00. Prosty model najmniejszych kwadratow na 8 punktach: czas [s/MB] = 0,131 + 0,00069 x (tysiace pre-tokenow/MB), R2 = 0,96, wiec ok. 0,7 ms na kazde 1000 pre-tokenow ponad stala 0,13 s/MB. Przy 8 punktach to opis, nie dowod przyczynowy.
2. **v8 jest wolny, bo ma najkrotsze pre-tokeny** (8,2 B, 122 tys./MB wobec 34 do 54 tys. u pozostalych) i najdluzszy regex (8 alternatyw, klasy `\p{Lu}`, `\p{Ll}`, `\p{M}`). pOnczek jest szybki, bo jego regex tnie tekst na ok. 29-bajtowe kawalki (cala linia), przy czym najdluzszy kawalek ma 26 831 B (zminimalizowany JSON), co nie spowalnia sredniej.
3. **Cache slow w domyslnej konfiguracji nic nie daje** (pojemnosc 0 zmienia czas o -5% do +10%, czyli w granicach szumu); nielimitowany cache przyspiesza o 6 do 41%, najwiecej u v8 i Qwen3. Przyczyna: unikalnych pre-tokenow jest 17 do 24% wystapien (u o200k 5%), a pre-tokeny Slayer sa dlugie i rzadko sie powtarzaja. To jest czynnik drugorzedny (kilkanascie procent), nie wyjasnia rozrzutu 1,45x miedzy v8 a pOnczkiem.
4. **Scalenia to 39 do 57% czasu u kandydatow, tylko 17% u o200k.** o200k ma `ignore_merges=true` (token calego slowa z slownika bez scalania), a Slayer nie; to wyjasnia, dlaczego o200k z 5-bajtowymi pre-tokenami (196 tys./MB) jest wolniejszy od pOnczka tylko 1,4x, nie 5x. Qwen3 jest wolniejszy od o200k mimo podobnej liczby pre-tokenow: ma normalizator NFC w pliku i brak `ignore_merges` (nie izolowalismy ktory z nich decyduje; to hipoteza).
5. **Nie wyjasnia predkosci:** liczba scalen (65-131 tys.), 256 added tokens, rozmiar slownika w zakresie 64k-128k (128k jest o 2-4% wolniejszy, w szumie), `lookahead` w regexie (1 do 2 u wszystkich).

### 2.4. Pomiary Ani i pOnczka: czemu liczby sie roznia

- Ania podaje 60,0 MB/s (tok64k) i 36,9 (v8) w skryptach Arka (`Ania/tok64k/arek-method/results_speed.json`, `arek-method/tokbench.py:238-247`): `encode_batch` (wielowatkowo, domyslna liczba watkow), 2000 dokumentow PL (`pl_fineweb2_late`), jeden przebieg, bez rozgrzewki, tokenizery po kolei. Iloraz 1,63. Wlasny benchmark Ani (`code/bench.py:28-30, 223-232`, `results/bench2.md`): jeden watek (`RAYON_NUM_THREADS=1`), `encode` po dokumencie, 2000 dokumentow PL + 500 kodu, jedna rozgrzewka, wynik 6,72 vs 5,13 MB/s, iloraz 1,31.
- Nasz pomiar jednowatkowy daje iloraz Ania/v8 **1,30** (PL 1,20), czyli zgadza sie z jej bench (1,31). Wielowatkowo mierzymy 1,39 (PL 1,46) przy 6 watkach; jej 1,63 powstaje w innych warunkach (wiecej watkow, jeden przebieg, v8 mierzony pierwszy, a w tym trybie wyniki zaleza od obciazenia: nasz pierwszy, zepsuty przebieg dawal ilorazy od 0,4 do 2,6).
- pOnczek: 4,3 MB/s vs 2,0 u v8, "ponad 2x" (README:44; `results/x2_results.json`, pole `hygiene.MB_s`; `eval_harness.py:229-233`): jedno `tk.encode(sample_code)` na jednym dlugim napisie kodu, jeden pomiar, bez powtorzen i rozgrzewki, Windows. Nasz pomiar na kodzie: 6,0 vs 4,1 MB/s (1,46x), na calosci 1,45x. Kolejnosc sie zgadza (pOnczek najszybszy), wielkosc przewagi jest ok. 2/3 deklarowanej.
- Roznice metod w skrocie: tryb watkowy, domena, liczba przebiegow, rozgrzewka, kolejnosc, obciazenie. Iloraz jednowatkowy z rozgrzewka i powtorzeniami jest najbardziej odtwarzalny.

### 2.5. Czy to ma znaczenie wobec treningu i inferencji modelu

Zalozenia (rzad wielkosci, nie pomiar): model 4,2 mld parametrow, trening 6 x N = 25 GFLOP na token, 1 GPU H100 bf16 z ok. 40% wykorzystania szczytu (ok. 4,0e14 FLOP/s), 4,35 B na token (nasz (b) 64k).
- 1 GB tekstu = 2,3e8 tokenow = 5,8e18 FLOP = ok. 14 600 s (4 godziny) na jednym GPU. Jedna karta konsumuje ok. 16 tys. tokenow na sekunde = 0,07 MB/s tekstu.
- Tokenizacja 1 GB w jednym watku: v8 ok. 213 s, Ania 164 s, pOnczek 148 s, nasz 156 s (z naszych 4,7 / 6,1 / 6,8 / 6,4 MB/s). Roznica najwolniejszego i najszybszego ok. 65 s na GB, czyli 0,4% czasu jednego GPU, a tokenizacje robi sie raz, z wielu rdzeni, poza petla treningu.
- Przy tokenizacji "w locie" jeden rdzen (5-7 MB/s) wystarcza dla ok. 70-100 kart (0,07 MB/s kazda), wiec nie jest waskim gardlem.
- Inferencja: prefill 1 GB tokenow ~ 2 x 4,2e9 x 2,3e8 = 1,9e18 FLOP, ok. 1,3 godziny na H100 przy 40% szczytu, wobec 150-210 s tokenizacji jednego rdzenia (3-4% jednej karty, ulamek przy kilku rdzeniach). Generowanie (kilkadziesiat tokenow na sekunde na zapytanie) tokenizacja nie dotyka.
- **Wniosek: predkosc tokenizacji (1,0 do 1,45x miedzy kandydatami) nie powinna wplywac na wybor tokenizera.** Jedyne miejsce, w ktorym 1,4x moze miec znaczenie, to jednorazowe przetwarzanie bardzo duzych korpusow (setki GB), gdzie i tak decyduja rdzenie, nie wybor tokenizera.

### 2.6. Ograniczenia pomiaru

Maszyna byla wspoldzielona z trenowaniem innej sesji (wartosci bezwzgledne zanizone, stosunki bardziej wiarygodne); w trybie wielowatkowym tylko 3 powtorzenia i tylko jeden uzyteczny przebieg; kontrole cache i WordLevel mierzone przy wiekszym obciazeniu niz pomiar glowny; agent_dev tylko 3,5 MB i bez rozgrzewki; korelacje z 8 punktow; nie zmierzono wplywu normalizatora Qwen3 oddzielnie; regex "prostszy przy tym samym vocab" celowo nie testowany (zmienia wynik).

### 2.7. Pliki

`artifacts/predkosc/`: `bench.py`, `bench_data.py`, `bench_single.json`, `bench_batch.json` (odrzucony), `bench_batch2.json`, `analiza.py`, `kontrole.py`, `kontrole.json`, `analiza_kontrole.py`, `kontrole_podsumowanie.json`, `struct_stats.py`, `struct_stats.json`, `korelacja.json`, `struktura.py`, `sondy.py`, `sondy.json`, `probki2.py`, `nested_special.py`, `bpt.py`, `bpt_domeny.json`, `ci.py`, `ci.json`, `eval_pon.sh`, `eval_pon.md`, `pd_pon.csv`, `run_gates.sh`, `gates/*.json` (v8, ania64/128, pon64/96/128, nasz_data1g64, nasz_nested128_1g).
