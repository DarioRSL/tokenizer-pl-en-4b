# E-005: male modele rozniace sie tylko tokenizerem - plan (prerejestracja)

**Status: GOTOWE DO ZAMROZENIA (2026-12-07, wieczor). Start GPU wstrzymany decyzja Dario; nic nie uruchamiano na Vast.**
Zamraza koordynator (commit z data) PRZED treningiem pierwszego modelu. Zmiany wzgledem szkicu: sekcja 15.
Po zamrozeniu nie zmieniamy hipotez, reguly decyzji ani kontrastow glownych po zobaczeniu wynikow.
Kod: `model_ab/`, testy: `tests/test_model_ab.py`, smoke: `artifacts/e005-smoke/` (poza gitem).
Stan 2026-12-07: kod i smoke przeszly na MPS (Mac) i CPU; **nic nie uruchamiano na CUDA** (`torch.compile`,
bf16 i dobor `--micro-bs` na GPU sa nieprzetestowane; to sprawdza faza `calib`), zadna instancja GPU nie byla startowana.
Limit kosztu calosci: **30 USD (twardy)**, instancja na koncie vast Fabryki.

## 1. Pytanie i co test rozstrzyga

Kompresja (bajty na token) nie przewiduje jakosci modelu (pomiar Kacpra z zespolu: rho = 0,16). Jedyny test
jakosci to wytrenowanie kilku malych modeli, ktore roznia sie WYLACZNIE tokenizerem, i porownanie **bitow na
bajt (BPB)** na tym samym odlozonym tekscie. BPB = suma po tokenach z (-log2 p) / liczba bajtow tekstu
(`len(text.encode("utf-8"))`, po NFC). Mianownik jest bajtowy, wiec tokenizery o roznych slownikach sa
porownywalne.

**Rozstrzyga:** czy przy tym samym tekscie, tej samej architekturze i tym samym budzecie bajtow jeden
tokenizer daje nizszy BPB niz drugi na modelu rzedu 60M, czy roznica przekracza szum (ziarna, dokumenty).

**Nie rozstrzyga:**
- skali: 60M bez embeddingow (103M razem) to nie 4,2B. Embeddingi to tu 41% parametrow (przy 4,2B i d=3072
  ok. 4,7%, `PROGI.md`), wiec koszt duzego slownika jest w malym modelu zawyzony wzgledem docelowego;
- zbieznosci: 0,67 mld tokenow to ok. 11 tokenow na parametr ciala (Chinchilla: ok. 20), model jest
  niedouczony; ranking tokenizerow w rezimie niedouczonym moze sie roznic od rankingu w pelni wytrenowanego;
- jakosci zadan (MMLU, kod, narzedzia): BPB to model jezyka, nie zdolnosc; przewaga w BPB na kodzie nie znaczy
  poprawnego kodu;
- agenta w sensie wywolan narzedzi (patrz sekcja 4: domena agent to trajektorie SWE, jedno zrodlo);
- rozmiaru slownika w ogole (ramie 128k jest informacyjne, sekcja 9).

## 2. Hipotezy (dwustronne, zarejestrowane)

Wszystkie wagi: profil `publiczne-rowne` (po 25% PL / EN / kod / matematyka, srednia arytmetyczna BPB
per domena; BPB to koszt na bajt, wiec srednia wazona = koszt mieszanki). Agent raportowany osobno, poza srednia.

| id | kontrast (a vs b) | hipoteza zerowa | uwaga |
|---|---|---|---|
| K1 (glowny) | nasz kandydat 64k vs tok64k Ani | BPB rowne | kompresja tokenizerow blisko siebie (4,51 vs 4,37 B/tok mieszanki), roznica BPB moze byc mala |
| K2 (glowny) | nasz kandydat 64k vs Slayer v8 | BPB rowne | j.w. |
| K3 (glowny) | nasz kandydat 64k vs nasz wariant bez superwordow | BPB rowne | efekt superwordow: B/tok 4,51 vs 3,93 (+15%) |
| I1 (inf.) | tok64k Ani vs Slayer v8 | BPB rowne | do kontekstu, nie do reguly |
| I2 (inf.) | nasz 128k vs nasz 64k | brak roznicy | patrz sekcja 9, bez twierdzen o parytecie parametrow |

Wybieramy 3 kontrasty glowne z gory, nie wszystkie 6 par (mniej porownan = mniej falszywych alarmow).
Kierunku nie zakladamy: lepsza kompresja zmniejsza liczbe krokow predykcji, ale tokeny sa trudniejsze do
przewidzenia, wiec BPB moze wyjsc w obie strony (to jest sens tego eksperymentu).

## 3. Model (identyczny dla wszystkich tokenizerow, poza macierza embeddingow)

Llama-podobny, napisany od zera (`model_ab/model.py`): RMSNorm (przed uwaga i MLP, koncowy), RoPE (theta 10 000,
pary jako dwie polowki wektora), SwiGLU, uwaga wielogłowicowa z maska przyczynowa (`scaled_dot_product_attention`),
brak biasow, **tied embeddings**, inicjalizacja N(0; 0,02), wyjscia warstw rezydualnych skalowane 1/sqrt(2L).

| parametr | wartosc |
|---|---|
| d_model / warstwy / glowy (wymiar glowy) | 640 / 12 / 10 (64) |
| d_ff (SwiGLU, 3 macierze) | 1792 |
| kontekst treningu | 2048 tokenow |
| cialo (bez embeddingow) | 61,0 mln |
| embeddingi 64k / 128k (tied) | 41,9 mln / 83,9 mln |
| razem 64k / 128k | 102,9 mln / 144,9 mln |

Optymalizator i harmonogram (identyczne): AdamW (beta 0,9 / 0,95, eps 1e-8), szczytowe LR 1e-3, rozgrzewka
2% postepu, cosinus do 10% szczytu, weight decay 0,1 (macierze poza embeddingami), clip normy 1,0, bf16
(autocast) na CUDA, partia 131 072 tokenow na krok. **Harmonogram jest liczony od postepu przebiegu (krok /
liczba krokow), nie od numeru kroku**, wiec ma ten sam ksztalt w bajtach mimo roznej liczby krokow.
LR 1e-3 to wartosc zachowawcza, **niestrojona**. Pilot (sekcja 10) wybiera LR z {5e-4, 1e-3, 2e-3} **regula zapisana tu z gory**
(najnizsza srednia wazona BPB na DWOCH tokenizerach, naszym i Ani, remis = 1e-3), wartosc trafia do `lr.txt` i do `results.json`; zamrazamy regule, nie wartosc.

## 4. Dane: ten sam tekst, ten sam budzet bajtow, rozlaczne z tokenizerami

**Budzet: 2,0 GB tekstu na model** (po obrobce: NFC, bez napisow `<|...|>`, dokumenty 200 < znaki < 60 000), ok. 0,41-0,51 mld tokenow, 3,1-3,9 tys. krokow,
ok. 7 tokenow na parametr (razem), ok. 7-8 na parametr ciala. Powod wyboru 2 GB zamiast 3 GB: **pula kodu**. Wymagane 25% mieszanki to 500 MB kodu na trening (750 MB przy 3 GB) plus eval;
surowa pula `the-stack-smol-xl` dla 8 jezykow to ok. 833 MB JSON (suma wag w `data_spec.json`), po filtrze licencji (MIT/Apache/BSD/ISC/...) i dlugosci (< 60 000 znakow)
zostanie wyraznie mniej (rzedu 60-85%, **nie zmierzone**: niczego nie pobierano). 3 GB prawie na pewno skonczyloby sie bledem `NIEDOBOR`, 2 GB ma szanse sie zmiescic, a jesli nie,
`build_corpus` konczy sie bledem zanim sciagnie PL i EN (kod jest budowany pierwszy, kilka minut platnego czasu), i wtedy koordynator zmniejsza mieszanke kodu albo budzet (patrz sekcja 14, ryzyka).
Koszt 2 GB to ok. x0,67 kosztu 3 GB. Wiecej tekstu nie jest potrzebne do pytania "czy roznica przekracza szum", a oszczednosc pozwala wlaczyc pilot LR i ramie 128k w limicie 30 USD.

**Mieszanka (jak trening tokenizera, udzialy bajtowe):** PL 35 / EN 28 / kod 25 / agent 7 / matematyka 5.
Kazdy shard (16 MB, granice na dokumentach, ten sam dla wszystkich tokenizerow) zawiera te proporcje, wiec
dowolny prefiks shardow ma te sama mieszanke.

### 4.1 Rownosc bajtow z konstrukcji

- Korpus budujemy raz (`build_corpus.py`), potem tokenizujemy kazdym tokenizerem (`prepare_tokens.py`).
  Tokenizer nie decyduje, ktore dokumenty trafiaja do treningu.
- Kolejnosc shardow zalezy WYLACZNIE od ziarna (`bpb.shard_order`), nie od tokenizera. Kazdy przebieg zuzywa
  wszystkie shardy (jedna epoka po calym zestawie), wiec bajty treningu sa identyczne u wszystkich tokenizerow
  i u wszystkich ziaren (ziarno zmienia kolejnosc shardow i inicjalizacje, nie zbior tekstu).
- Kontrole: `prepare_tokens` porownuje bajty (run_all.sh przerywa przy roznicy); kazdy `results.json` zapisuje
  liste (shard, bajty) i jej sha256; `analyze.py` sprawdza rownosc listy miedzy tokenizerami dla kazdego ziarna
  oraz rownosc bajtow evalu.
- **Skutek uboczny, ktory jest czescia pomiaru:** rozne tokenizery maja rozna liczbe tokenow, wiec rozna
  liczbe krokow (smoke: 210 vs 217; w pelnej skali przy 2 GB ok. 3 380 vs 3 890 krokow przy 131k tokenow/krok). Lepszy
  kompresor robi mniej krokow gradientu na ten sam tekst i zuzywa mniej FLOPs. Raportujemy kroki i FLOPs per
  tokenizer obok BPB. Alternatywa "te same kroki" (partia stala w bajtach) zmieniłaby pytanie na "jakosc przy
  rownym koszcie krokow" i nie jest rejestrowana.

### 4.2 Rozlacznosc z danymi tokenizerow (trzy warstwy, `model_ab/disjoint.py`)

Dane Ani i v8 maja wlasne manifesty. **Ania:** `Ania/tok64k/corpus/manifest.json` + `excluded.json` (sha256 pliku manifestu = `corpus_manifest_sha256` w `cleanl16_manifest.json`, a sha tokenizera = jej `tokenizer.json`; sprawdzone).
**Slayer v8** nosi wewnetrzna nazwe buildu `v9d` (sha `42fd6800...` = sha pliku `tokenizer.json` v8, sprawdzone); korpus buduje jego baza `v9base56c`, a `v8_manifest.json` ma INNY sha (`acc0b578...`, wczesniejszy build). Do kontroli podajemy WSZYSTKIE trzy (`v8_manifest`, `v9base56c_manifest`, `v9d_manifest`) plus `v8_exclude.json`. **Nasze:** `data/manifest.json`. Sprawdzamy:

1. **Plik:** zaden plik (repo, sciezka) ze specyfikacji (`model_ab/data_spec.json`) nie wystepuje w zadnym manifescie
   (113 par w manifestach; kontrola: `python -m model_ab.disjoint --spec ... --manifest ...` ze wszystkimi powyzszymi manifestami, wynik 2026-12-07: 0 naruszen).
2. **Rodzina:** aliasy tego samego tekstu sa zakazane w calosci: Wikipedia (Ania: `wikimedia/wikipedia`, my:
   dynaword/wikipedia), glaive (u wszystkich trzech, Ania uzyla calego pliku JSON), rodzina github-code
   (`github-code-clean` u Ani i v8, `codeparrot-clean-*` u nas to ten sam rodowod GitHub). Sama nazwa pliku nie wystarcza.
3. **Dokument:** `build_corpus.py` buduje eval PRZED treningiem i dedupuje po sha256 tekstu (trening nie zawiera dokumentu
   z evalu); opcja `--forbidden-hashes` odrzuca dokumenty z naszych `data/raw/*`. Dla korpusow Ani i v8 NIE mamy tekstow,
   wiec tej warstwy nie da sie na nich sprawdzic (ograniczenie, nie dowod rozlacznosci).

Dev-zestawy repo (7 plikow `data/raw/test`, `agent_dev`) NIE sa uzywane jako eval E-005: nasz kandydat byl na nich
wybierany, a Ania na swoich stroila warianty. Eval E-005 to osobne pliki (nizej), nieogladane przed pomiarem.

Zrodla wg `data_spec.json` (pliki wyczytane z listy plikow Hub 2026-12-07; **niczego nie pobierano**):

| domena | trening | eval | uwaga |
|---|---|---|---|
| PL | fineweb-2 `003_00000` (65%), finepdfs-edu `000_00005` (35%) | fineweb-2 `003_00001`, finepdfs-edu `000_00006` | bez Wikipedii i dynaword |
| EN | fineweb-edu `sample/100BT/005_00000` | `006_00000` | |
| matematyka | finemath-4plus `00040-of-00064` | `00041-of-00064` | |
| kod | the-stack-smol-xl: python, javascript, java, c, c++, c#, php, ruby | python, js, java; dokumenty wylaczone z treningu po sha256 | OTWARTE, patrz nizej |
| agent | nebius/SWE-agent-trajectories `00003`, `00004` | `00007` | OTWARTE, patrz nizej |

**Kod (otwarte):** Python z codeparrot (nasz trening i test) nalezy do rodziny github-code uzytej przez Anie i v8, wiec odpada. `the-stack-smol-xl`: Ania uzyla z niego innych jezykow
(rust, ts, go, sql, shell, kotlin, dart, dockerfile, makefile, proto, r), ale tekst pochodzi z GitHuba, wiec rozlacznosc na poziomie dokumentu wzgledem jej korpusu jest NIEZNANA.
Pule: python, js, java, c, c++, c#, php, ruby = ok. 833 MB surowego JSON; po filtrze licencji (permisywne, jak u Ani) i dlugosci zostanie mniej, a potrzeba ok. 750 MB treningu plus
eval. Wiec prawdopodobny jest niedobor: `build_corpus` buduje kod PIERWSZY (`pool_order`) i konczy sie bledem `NIEDOBOR` zanim zacznie sciagac PL i EN (nie placimy za strumieniowanie
duzych domen, zeby potem wpasc). Wtedy: mniejszy budzet (2 GB wymaga ok. 500 MB kodu) albo inna mieszanka (decyzja Dario, mieszanka jest czescia prerejestracji). Format `data.json`
(JSONL z polami `content` i `max_stars_repo_licenses`) potwierdzony tylko z kodu Ani, bez pobierania. Eval kodu to wiele jezykow, nie sam Python (inny rozklad niz E-003).
**Agent (otwarte):** glaive, Nemotron-Agentic, SWE-Gym, Toucan, xlam, APIGen, OpenThoughts i commitpackft sa w danych Ani i/lub v8; zostaje jedno zrodlo, trajektorie SWE
(cc-by-4.0, nasz tokenizer widzial z niego tylko shard `00000`). "Agent" w E-005 znaczy zatem dlugie sesje naprawy kodu, nie wywolania narzedzi w JSON. To zaweza wnioski o domenie agent
(Slayer i Ania trenowaly na 10-11% agenta). Rewizje zbiorow w `data_spec.json` to pelne 40-znakowe sha z 2026-12-07; `build_corpus` zapisuje rozwiazane rewizje w manifescie korpusu.

### 4.3 Eval

Odlozony tekst: ok. 3 MB na domene (5 domen, ok. 15 MB), po 600-1500 dokumentow. Dokument oceniany jest
w calosci: `[BOS] + tokeny`, okna przesuwne po 2048 tokenow ze skokiem 1024 (kazdy token oceniany dokladnie raz,
poza pierwszym oknem kontekst >= 1024 tokenow; `bpb.window_plan`, przetestowane). BOS (`<|bos|>`, ten sam
konwencjonalnie we wszystkich czterech tokenizerach) nie jest oceniany; pierwszy prawdziwy token jest oceniany
z samym BOS jako kontekstem. Wynik per dokument (domena, id, bajty, bity, tokeny) trafia do `per_doc.jsonl`,
co umozliwia sparowany bootstrap. Kontrole w `prepare_tokens`: `decode(encode(x)) == x` (wszystkie dokumenty evalu,
co 50. treningowy), zaden dokument nie koduje sie do tokenu specjalnego (wstrzykniecie), id w slowniku.
Tokenizery (v8, Ania, nasze) nie maja normalizera w pliku; korpus jest raz znormalizowany do NFC dla wszystkich.

## 5. Kontekst: tokeny czy bajty

Dwie opcje: (a) rowna dlugosc kontekstu w TOKENACH, (b) rowna w BAJTACH. Przy (a) lepszy kompresor widzi w oknie wiecej
tekstu (ok. +3% bajtow kontekstu miedzy v8 a naszym kandydatem, +15% miedzy kandydatem a wariantem bez superwordow),
co ma pomagac BPB niezaleznie od "jakosci tokenow". Przy (b) trzeba zmieniac dlugosc sekwencji per tokenizer, co psuje
statyczne ksztalty (`torch.compile`) i rowna liczbe tokenow w partii.

**Propozycja: (a) jako glowny trening i ocena.** Uzasadnienie: tak dziala wdrozony model (kontekst jest limitem w tokenach,
a przewaga kompresji jest jego realna zaleta), prostsze i stabilniejsze obliczeniowo. **Rejestrowana czulosc (tylko eval,
bez dotreningu):** ten sam model oceniany z kontekstem rownym w bajtach (6144 B, `eval_bytes_ctx.py`: ctx w tokenach =
6144 / sredni B/tok treningu). Jesli glowny i czulosciowy wynik daja ta sama kolejnosc, wniosek jest odporny; jesli sie
roznia, roznica jest mierzalnym wkladem "wiekszego okna w bajtach" i opisujemy ja osobno.

## 6. Ziarna, statystyka, regula decyzji

- **3 ziarna na tokenizer** (ziarno 0 zarezerwowane dla pilota LR, poza macierza) (te same ziarna 1, 2, 3 dla wszystkich, wiec porownania sa sparowane). Ziarno zmienia
  inicjalizacje i kolejnosc shardow, nie zestaw tekstu. 3 ziarna daja tylko przyblizony rozrzut; nie udajemy,
  ze to wystarczy do estymaty wariancji.
- Przedzial roznicy: bootstrap sparowany po dokumentach (2000 losowan, ziarno 20261207), te same dokumenty dla obu modeli,
  losowanie osobno w kazdej domenie, wagi stale, roznica uśredniona po ziarnach (`analyze.py`).
- **Regula (propozycja do zamrozenia):** roznica BPB (a - b) jest "rzeczywista" tylko gdy (i) przedzial 95% nie obejmuje 0
  ORAZ (ii) roznica ma ten sam znak w KAZDYM z 3 ziaren. Inaczej "szum". Przedzial obejmujacy 0 to szum, nie "brak
  roznicy". Dodatkowo raportujemy, czy roznica przekracza prog istotnosci praktycznej **0,5% sredniego BPB** (propozycja;
  mniejsze roznice nazywamy "mierzalne, ale praktycznie pomijalne"); przedzial calkowicie w +-0,5% to "rownowazne" (zaimplementowane w `analyze.py`: pole `practical`; skala = wazone BPB tokenizera b).
- Wynik pokazujemy per domena (czy zysk nie jest kosztem innej) i z krokami/FLOPs per tokenizer.
- Wniosek o rozmiarze slownika dla 4,2B NIE wynika z tego testu bez dodatkowego zalozenia o przenoszeniu skali.

## 7. Szacunek obliczen (`python -m model_ab.estimate --budget-gb 2`; tabela ponizej jest policzona dla 3 GB: dla 2 GB tokeny, kroki i FLOPs x0,667)

B/tok mieszanki to srednia harmoniczna z B/tok per domena (pomiar 2026-12-07 na zestawach testowych repo):
nasz def64 4,514; nasz bez superwordow 3,925; Ania tok64k 4,365; v8 4,388; nasz def128 4,913.
FLOPs trening na token: 6 x (cialo + macierz wyjsciowa) + 12 x L x d x ctx (uwaga, bez korekty na maske):
**N razem** (z embeddingami; logity liczymy, bo tied macierz jest mnozona na wyjsciu) = 102,9 mln -> 617 mln FLOPs/token;
**N bez embeddingow** = 61,0 mln -> 366 mln FLOPs/token; uwaga ok. 189 mln. Logity to 40% 6N, ok. 31% calosci FLOPs.

| tokenizer | tokeny (3 GB) | kroki | FLOPs/przebieg (razem + uwaga) | 6 x N_cialo x tok | 6 x N_razem x tok |
|---|---:|---:|---:|---:|---:|
| nasz def64 | 0,665 mld | 5 070 | 5,36e17 | 2,43e17 | 4,10e17 |
| nasz bez superwordow | 0,764 mld | 5 831 | 6,16e17 | 2,80e17 | 4,72e17 |
| Ania tok64k | 0,687 mld | 5 243 | 5,54e17 | 2,51e17 | 4,24e17 |
| Slayer v8 | 0,684 mld | 5 216 | 5,51e17 | 2,50e17 | 4,22e17 |
| nasz def128 (ramie inf.) | 0,611 mld | 4 659 | 6,46e17 | 2,23e17 | 5,31e17 |

**Macierz 4 tokenizery x 3 ziarna: 6,8e18 FLOPs przy 3 GB; przy wybranych 2 GB 4,5e18** (z ramieniem 128k x 3: 5,8e18). Przebiegi 2 GB: nasz 0,443 mld tok / 3 380 krokow / 3,57e17 FLOPs; nosuper 0,510 / 3 888 / 4,11e17; Ania 0,458 / 3 496 / 3,69e17; v8 0,456 / 3 477 / 3,67e17; 128k 0,407 / 3 106 / 4,31e17.
Zwracamy uwage: 128k ma mniej tokenow, ale WIECEJ FLOPs na przebieg (wieksze logity), czyli w tym rezimie
koszt na bajt rosnie (zgodne z `docs/rodzina-modeli.md`).

## 8. Wybor GPU: tylko odczyt cen (zadnej instancji nie startowano)

**Ceny odczytane 2026-12-07 ok. 18:27 CET i beda do ponownego sprawdzenia przy faktycznym starcie** (ceny i dostepnosc zmieniaja sie w ciagu minut; odczyt 18:05 dal inne
oferty i ceny). Odczyt CLI `vastai search offers` z kluczem konta Fabryki podanym jawnie `--api-key` (domyslny plik klucza CLI `~/.config/vastai/vast_api_key` moze wskazywac konto prywatne).
Filtry: `reliability>=0.98 disk_space>=150 inet_down>=500 cuda_vers>=12.8 rentable=true verified=true`, po jednej klasie GPU (A100 PCIe/SXM4, H100 SXM/NVL, L40S, RTX 4090/5090), hosty z Chin odrzucone,
maks. 64 oferty na zapytanie. Skrypt zestawienia: `python -m model_ab.estimate --offers <plik>`; dane surowe z 18:05: `artifacts/e005-smoke/offers_20261207.json`.
**Saldo konta Fabryki: kredyt 29,79 USD** (18:27; o 3,15 USD mniej niz w odczycie 18:05, patrz ryzyka w sekcji 14: na koncie dzialaja DWIE cudze instancje, 5090 po 0,67 USD/h i 8x RTX 4090 `tokab-30m` po 3,04 USD/h).

Modele przepustowosci (nie wiemy, ktory jest blizej prawdy, wiec oba): **M1** szczyt bf16 producenta x MFU (0,28 H100, 0,35 reszta), **M2** proporcjonalnie do `dlperf` Vast (kotwica A100).
Rozstrzygnie `calib` na instancji (5-10 min, tok/s zmierzone). Koszt = (czas przebiegow + 1,0 h startu) x ($/h + dysk 120 GB) x **1,15 bufora**; dla budzetu 2 GB, 4 tokenizery x 3 ziarna.

| oferta (GPU x n, id, region) | $/h z dyskiem | niezaw. | siec down Mb/s | wall (h) M1 / M2 | koszt calosci M1 / M2 (z buforem 15%) | MFU x0,7 (M1) | +128k x3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A100 PCIe x2, 48181982, Texas US** | 1,11 | 0,993 | 671 | 6,8 / 7,2 | **$8,7 / $9,2** | $11,8 | +$1,8 |
| A100 PCIe x2, 54822827, Japonia (zapasowa) | 1,34 | 0,995 | 5 532 | 6,8 / 7,2 | $10,4 / $11,1 | $14,2 | +$2,2 |
| A100 PCIe x1, 64403321, US | 0,56 | 0,982 | 526 | 12,5 / 12,8 | $8,1 / $8,3 | $11,2 | +$1,8 |
| A100 PCIe x1, 49317262, Idaho US (40 GB) | 0,64 | 0,987 | 2 013 | 12,5 / 12,4 | $9,1 / $9,1 | $12,7 | +$2,1 |
| L40S x2, 56268724, RPA | 1,59 | 0,996 | 2 243 | 6,0 / 6,2 | $11,0 / $11,3 | $14,9 | +$2,3 |
| RTX 5090 x1, 45520223, Korea | 0,52 | 0,996 | 624 | 18,1 / 6,6 | $10,7 / $3,9 | $15,1 | +$2,5 |

Dane surowe odczytu (bez klucza): `artifacts/e005-launch/offers_20261207_1827.json` (inny format niz starszy plik, `estimate.py --offers` czyta tylko stary). Dla RTX 4090/5090 M1 i M2 rozjezdzaja sie ponad dwukrotnie (benchmark `dlperf` niewiarygodny), dlatego rekomendacja jest A100.

**Rekomendacja: oferta 48181982 (2x A100 PCIe 40 GB, Texas, 1,11 USD/h z dyskiem, niezawodnosc 0,993, CUDA max 13.5, sterownik 620.70, siec 671 Mb/s).** Dwa GPU: 7 h zegarowo (przebiegi niezalezne, jeden na GPU, szeregowanie
seed-major), koszt calosci szacowany **ok. 9 USD (macierz) + ok. 1 USD (pilot LR) + ok. 2 USD (128k) = ok. 12 USD**, w wariancie pesymistycznym (MFU x0,7) ok. 16 USD. Przy limicie 30 USD zapas ok. 14 USD.
Zapasowa: **54822827 (2x A100 PCIe, Japonia, 1,34 USD/h, siec 5,5 Gb/s)**: ok. 11 + 3 = 14 USD. Siec 671 Mb/s oznacza pobranie ok. 2 GB tekstu w minutach, nie godzinach, wiec nie jest waskim gardlem.
Odrzucone: pojedyncze 5090/4090 (M1: >18 h, niepewna przepustowosc), H100 (najdrozsze za godzine, korzysc tylko w M2).
Rozstrzygniecie: **pierwsze 5-10 minut to `calib`**; jesli prognoza macierzy (bench_speed) przekracza limit, instancje niszczymy i bierzemy inna.

## 9. Opcjonalnie 128k (ramie informacyjne)

Wiekszy slownik oznacza wieksza macierz embeddingow (tu 83,9 mln wobec 41,9 mln; razem 144,9 mln wobec 102,9 mln). **Nie wyrownujemy
parametrow** i nie twierdzimy parytetu: wyrownanie przez zmniejszenie d_model albo warstw zmieniloby tez cialo modelu i rozmylo
izolacje czynnika "tokenizer". Raportujemy: BPB per domena, FLOPs na bajt (wyzsze niz 64k, sekcja 7), parametry razem i bez embeddingow.
Odpowiedz na "czy 128k sie oplaca" daje reguła z `PROGI.md` (koszt na bajt), a E-005 dodaje tylko ramie jakosci przy
niewyrownanym koszcie. Koszt ramienia przy 2 GB: ok. +$2. **Domyslnie wlaczone jako ostatnie w kolejce** (tokenizer `ours-def128` = `def128_1g`, ten sam przepis 1 GB); straznik kosztu rezygnuje z niego pierwszy (plik `SKIP_EXTRA`).

## 10. Harmonogram i etapy (kolejnosc: kazdy ukonczony etap daje wynik)

1. **Zamrozenie** tego pliku (hipotezy, kontrasty, regula, regula doboru LR, budzet, zrodla, mieszanka) i commit z data.
2. **`calib`** (5-10 min, `start_remote.sh ... calib`): CUDA, bf16, `torch.compile`, pamiec, tok/s dla 64k i 128k (`calib64.json`, `calib128.json`) i prognoza macierzy. Decyzja koordynatora: kontynuowac czy zniszczyc instancje.
3. **`data`**: kontrola rozlacznosci (`disjoint.py`, 0 naruszen sprawdzone lokalnie z paczka), budowa korpusu 2 GB (kod pierwszy), tokenizacja 5 tokenizerow, rownosc bajtow.
4. **Pilot LR** (ok. $1): 2 tokenizery (nasz `ours-def64` i Ania) x LR {5e-4, 1e-3, 2e-3}, ziarno 0, 1/4 shardow (ok. 0,5 GB), bez tego w macierzy. Regula doboru w sekcji 3; `E005_PILOT=0` = stale 1e-3.
5. **Macierz seed-major**: ziarno 1 dla 4 tokenizerow, potem ziarno 2, potem ziarno 3 (po ziarnie 1 jest juz pelny wynik sparowany dla kazdego kontrastu), na koncu **128k x 3 ziarna** (jesli straznik nie zrezygnuje). Wznawialne (`ckpt.pt` co 500 krokow, `DONE`).
6. **Analiza** (`analyze.py`), paczka wynikow, odbior (pull po `RESULTS_ACK` albo push), zniszczenie instancji (decyzja koordynatora; samozniszczenie domyslnie WYLACZONE).
Tokenizery: `ours-def64` w paczce = **przepis `data1g64`** (domyslny przepis na 1 GB danych, przyjety regula E-004; nazwa `def64` zostaje w `analyze.py` dla zgodnosci), `ania-tok64k`, `slayer-v8`, `ours-nosuper64`
(**uwaga: wytrenowany na 300 MB, kandydat na 1 GB, patrz ryzyka**), `ours-def128` = `def128_1g`. Paczka: `model_ab/pack_launch.sh` -> `artifacts/e005-launch/` (sha256 w `SHA256SUMS`). Jesli E-006 zmieni kandydata, podmien plik `ours-def64.json` i powtorz pack.

## 11. Samozniszczenie instancji (mechanizm, bez klucza w plikach)

Zrodlo: dokumentacja Vast (`docs.vast.ai/guides/instances/docker-environment`): w kontenerze istnieja `CONTAINER_ID` i `CONTAINER_API_KEY` (klucz instancyjny), `vastai destroy instance $CONTAINER_ID`.
`run_all.sh` (faza `deliver`): po spakowaniu wynikow (`e005-wyniki.tgz` bez wag) liczy sha256; **push** (`E005_DEST`) albo **pull** (czeka do `E005_ACK_TIMEOUT_MIN`=120 na `RESULTS_ACK`);
`E005_SELF_DESTRUCT=1` + potwierdzony odbior = `vastai destroy`, brak potwierdzenia = tylko `stop` (nadal nalicza za dysk), nigdy destroy bez odbioru; preflight przy `SELF_DESTRUCT=1`;
oczekiwanie na ACK jest platne (120 min = ok. 2,3 USD przy 2x A100). **Domyslnie WYLACZONE** (`start_remote.sh` ustawia `E005_SELF_DESTRUCT=0`); decyzje o zniszczeniu podejmuje koordynator po odbiorze.

## 12. Etykieta instancji, komenda startu, sekwencja (NIE uruchamiac bez decyzji Dario)

Etykieta: `Dario | s-4b9d487a | tokenizer E-005 male modele | 2026-12-07` (data startu do potwierdzenia; przy innej zmien ostatni czlon).
Klucz SSH poda: konto Fabryki ma zarejestrowany `vast-pod-fabryka` (id 1996940, ssh-ed25519, koncowka `...rSyV39vf6DAL`, odcisk `SHA256:P+gu/wBd+EbMp7SIhWr3BMzNvIEhtPmkA+9pk1jVexQ`), zgodny z `~/.config/vast_pod_fabryka.pub`; Vast dodaje klucze konta do nowych instancji.

```bash
# 0. przed startem: ponowny odczyt cen/oferty i salda; sprawdz, czy oferta 48181982 jest nadal dostepna; policz $/h = dph_total + 80*storage_cost/730
KEY=$(cat ~/.config/vast_ai_fabryka.key)
vastai show user --api-key "$KEY" --raw | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['credit'])"
vastai show instances --api-key "$KEY"    # cudze instancje na koncie pala ten sam kredyt!
# 1. utworzenie (koszt zaczyna sie tu)
vastai create instance 48181982 --api-key "$KEY" --image pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel --disk 80 --ssh --direct --cancel-unavail \
  --label "Dario | s-4b9d487a | tokenizer E-005 male modele | 2026-12-07" \
  --onstart-cmd 'apt-get update -qq && apt-get install -y -qq tmux rsync; mkdir -p /workspace/e005; touch /workspace/e005/ONSTART_DONE'
# 2. po ~2 min (status running; ID z wyniku): paczka + calib
model_ab/pack_launch.sh                      # jesli kod sie zmienil po ostatnim pakowaniu
model_ab/start_remote.sh <ID> <USD_PER_H> calib
model_ab/peek.sh <ID>                         # wynik calib64.json w logu / status.json: tok/s, MFU, pamiec, prognoza godzin
# 3. decyzja koordynatora, potem pelny przebieg (dane -> pilot -> macierz) i straznik na Macu:
model_ab/start_remote.sh <ID> <USD_PER_H> all
model_ab/watch.sh <ID> 30 <USD_PER_H>        # w osobnej konsoli; konczy sie kodem != 0 przy kazdym z warunkow
```
`start_remote.sh` ustawia: `E005_USD_PER_H`, `E005_USD_LIMIT=30`, `E005_START_EPOCH` (z `start_date` instancji), `E005_BUDGET_GB=2`, `E005_SELF_DESTRUCT=0`, `E005_EXTRA_TOKENIZERS=ours-def128`, tmux `e005`.
Obraz `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel` (tag istnieje, sprawdzony 18:3x; `devel`, bo `torch.compile` potrzebuje kompilatora C).

## 13. Wyniki smoke (lokalny Mac, MPS; to NIE sa wyniki E-005)

Korpus smoke = zestawy testowe repo (8,01 MB, 8 shardow, zbudowane tym samym `build_corpus.py`), 2 tokenizery (nasz def64, Ania tok64k) x 2 ziarna,
model 2 warstwy d=128, ctx 256, 8 192 tokenow na krok. Kontrole: bajty treningu rowne u obu tokenizerow (8 008 619), bajty evalu rowne w 5 domenach,
ta sama lista shardow i sha256 dla tego samego ziarna (`analyze.py`: "Rownosc bajtow: OK"); kroki 204 (nasz) vs 210 (Ania), bo Ania ma wiecej tokenow
(1,72 mln wobec 1,67 mln). Wazone BPB (`publiczne-rowne`) spada z ok. 3,8 na starcie do 2,79 (nasz) i 2,78 (Ania); roznica +0,0125 (+0,45%), przedzial
-0,05%..+0,93%, zgodny znak w obu ziarnach, przedzial obejmuje 0 = szum (to model 0,4M parametrow ciala na 8 MB: nie wolno tego czytac jako wynik).
Czulosc kontekstu w bajtach (`eval_bytes_ctx`, 1100 B): BPB prawie bez zmian, kolejnosc ta sama. Wznowienie z `ckpt.pt` po przerwaniu dziala.
Przepustowosc modelu docelowego (103M) na MPS: ok. 4 000 tok/s w fp32. Testy: `uv run --with torch pytest tests/test_model_ab.py` (14 przechodzi;
bez torcha 11 przechodzi, 3 pomijane). **Nie sprawdzono na CUDA:** `torch.compile`, bf16, `fused` AdamW i dobor `--micro-bs`.

## 14. Obserwowalnosc, straznicy i ryzyka

**Na podzie** (wszystko w `tmux` sesji `e005`, wejscie: `ssh ... -t 'tmux attach -t e005'`, wyjscie Ctrl-b d): logi `/workspace/e005/logs/*.log` (`run_all.log`, `train-<tok>-s<ziarno>.log`, `pilot-*`, `calib.log`, `status.log`),
`/workspace/e005/status.json` co 60 s (demon `model_ab/status.py`): faza, aktywne przebiegi (tokenizer/ziarno, krok/kroki, tok/s, strata, szac. BPB treningu, ostatnia ewaluacja), ETA, GPU z `nvidia-smi` (util, pamiec, temp, moc),
czas od startu, szacowany koszt i projekcja calosci, stan straznika, ostatni blad z logow. `phase.json`: calib, calib_done, data, pilot, train, pack, done | failed, stopped.
**Straznik kosztu na podzie (`status.py`)**: po kalibracji liczy projekcje = (czas od startu + pozostala praca / zmierzone tok/s) x $/h. Projekcja > 97% limitu: najpierw plik `SKIP_EXTRA` (bez 128k), potem `STOP`;
wydatek >= 95% limitu: `STOP` bez wzgledu na projekcje. `STOP`: `train.py` zapisuje `ckpt.pt` i konczy (kod 3), `run_all.sh` nie startuje nowych przebiegow, faza `stopped`; instancji nie niszczy. Wznowienie: `rm /workspace/e005/STOP` (start_remote robi to sam) i `all`.
Przed kalibracja straznik nie ma projekcji (tylko limit wydatku); `run_all.sh` odmawia pracy bez `E005_USD_PER_H`.
**Na Macu**: `model_ab/peek.sh <ID> [linie]` (jedna linia: status.json + ostatnie linie najnowszego logu + nvidia-smi + tmux; klucze z `~/.config`, niczego nie wypisuje); `model_ab/watch.sh <ID> <limit> <$/h>` (co 15 min pod `caffeinate -i`,
log `artifacts/e005-run/watch.log`). Kody wyjscia watch (wszystkie != 0): 10 faza done, 2 instancja zniknela/nie dziala, 3 blad SSH 2x z rzedu, 4 bezczynnosc GPU (< 10% w 2 odczytach, fazy calib/pilot/train),
5 status.json albo krok treningu stoi > 20 min, 6 koszt > 90% limitu (z `start_date` instancji), 7 faza failed/stopped lub guard STOP, 8 faza data > 90 min. Logika (`watch.decide`) i straznik (`status.snapshot`) przetestowane na atrapach (`tests/test_model_ab.py`, bez sieci); STOP w `train.py` sprawdzony na CPU.

**Ryzyka (nie zmierzone / nie przetestowane):**
1. **Kredyt dzielony z cudzymi instancjami.** Na koncie Fabryki dzialaja 2 instancje nie z E-005 (8x RTX 4090 `tokab-30m` 3,04 USD/h, 5090 0,67 USD/h = 3,7 USD/h lacznie); kredyt 29,79 USD spada szybciej niz wskazuje nasz licznik, a straznik liczy tylko nasz koszt. Przed startem ustalic z koordynatorem, czy te instancje maja dzialac.
2. **Pula kodu** (sekcja 4): 2 GB moze sie nie zmiescic; wynik poznamy w pierwszych minutach fazy `data`. Plan awaryjny: koordynator obniza udzial kodu (zmiana mieszanki = zmiana prerejestracji, wymaga nowego zamrozenia) albo `allow_shortfall`.
3. **CUDA nieprzetestowane**: `torch.compile`, bf16, fused AdamW, `--micro-bs` (8/16/32; 128k o polowe) i pamiec 40 GB przy 64k/128k logitach; sprawdza `calib`. Pierwsza kompilacja moze trwac kilka minut na kazdy przebieg.
4. **Mala kontrola K3**: `ours-nosuper64` powstal na 300 MB danych tokenizera, kandydat (`data1g64`) na 1 GB. Roznica K3 miesza efekt superwordow z efektem ilosci danych tokenizera (E-004 mierzyl data1g tylko +0,38% B/tok, wiec skala mala, ale to kontrast glowny). Rekomendacja: dotrenowac `nosuper64` na 1 GB lokalnie (ok. minuty, `artifacts/e004/variants.sh`) i podmienic plik w paczce; nie zrobilem tego (poza zakresem plikow).
5. Bramka E-004 (b): `nosuper64` ma 2 tokeny nieosiagalne (` I'`, ` you'`), czyli jest wadliwym wariantem kontrolnym; to cecha ablacji, nie blad, ale warto to wpisac przy interpretacji K3.
6. Pilot LR strojony na dwoch tokenizerach, nie na wszystkich; maly bias na korzysc ich i naszego; zrodlo szumu przy kontrastach rzedu 0,5%.
7. Paczka (kod) musi byc spakowana PO ostatniej zmianie `model_ab/`; tokenizery i manifesty w `SHA256SUMS`.
8. Oferta moze zniknac miedzy odczytem a startem (poprzedni odczyt: oferta 4x A100 znikla po minutach); `--cancel-unavail` w komendzie startu.

## 15. Zmiany wzgledem szkicu

- Budzet **3 GB -> 2 GB** (pula kodu, koszt); `data_spec.json: budget_bytes = 2 000 000 000`.
- Nasz tokenizer: placeholder `def64` -> **przepis `data1g64`** (regula E-004); dodane ramie `ours-def128` = `def128_1g`.
- Limit kosztu **25 -> 30 USD** (decyzja Dario); wybor oferty odswiezony (18:27), rekomendacja 2x A100 PCIe Texas, koszt calosci ok. 12 USD zamiast 12-19.
- **Pilot LR** jest teraz fazą maszynową z reguła doboru (2 tokenizery x 3 LR, ziarno 0) zamiast "opcjonalnego P0 na 1 tokenizerze".
- **Kolejnosc seed-major** (ziarno 1 dla wszystkich tokenizerow, potem 2, 3, na koncu 128k) zamiast tokenizer-major; faza `calib` na poczatku (64k i 128k, wyniki do JSON).
- Dodane: `status.py` (status.json + straznik kosztu z `SKIP_EXTRA`/`STOP`), obsluga `STOP` w `train.py`, `peek.sh`, `watch.sh`/`watch.py`, `pack_launch.sh`, `start_remote.sh`, testy atrap.
- Samozniszczenie: bez zmian w mechanizmie, domyslnie wylaczone.
- Wstrzymanie: start GPU wstrzymany decyzja Dario; ceny z sekcji 8 do ponownego sprawdzenia.
