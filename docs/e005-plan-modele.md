# E-005: male modele rozniace sie tylko tokenizerem - plan (prerejestracja)

**Status: SZKIC, NIE ZAMROZONE.** Zamraza koordynator (commit z data) PRZED treningiem pierwszego modelu.
Po zamrozeniu nie zmieniamy hipotez, reguly decyzji ani kontrastow glownych po zobaczeniu wynikow.
Kod: `model_ab/`, testy: `tests/test_model_ab.py`, smoke: `artifacts/e005-smoke/` (poza gitem).
Stan 2026-12-07: kod i smoke przeszly na MPS (Mac) i CPU; **nic nie uruchamiano na CUDA** (`torch.compile`,
bf16 i dobor `--micro-bs` na GPU sa nieprzetestowane), zadna instancja GPU nie byla startowana.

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
LR 1e-3 to wartosc zachowawcza, **niestrojona**; pilot P0 (sekcja 10) sprawdza 3 wartosci LR na jednym
tokenizerze zanim zamrozimy.

## 4. Dane: ten sam tekst, ten sam budzet bajtow, rozlaczne z tokenizerami

**Budzet:** propozycja **3,0 GB tekstu na model** (po obrobce: NFC, bez napisow `<|...|>`, dokumenty 200 < znaki < 60 000).
Uzasadnienie: 2 GB (ok. 7 tok/param razem) to dolna granica sensownosci i najtansza opcja (koszt x0,67);
3 GB to kompromis (0,67-0,76 mld tokenow, 5-6 tys. krokow, macierz 4 x 3 za ok. $12-20, sekcja 8); 4 GB daje
koszt x1,33 bez zmiany jakosci wniosku o rzedzie wielkosci. Wiecej tekstu sciagaloby tez problem
zrodel kodu (sekcja 4.2). Decyzja Dario: 2 / 3 / 4 GB.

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
  liczbe krokow (smoke: 210 vs 217; w pelnej skali ok. 5 070 vs 5 830 krokow przy 131k tokenow/krok). Lepszy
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

- **3 ziarna na tokenizer** (te same ziarna 1, 2, 3 dla wszystkich, wiec porownania sa sparowane). Ziarno zmienia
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

## 7. Szacunek obliczen (`python -m model_ab.estimate --budget-gb 3`)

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

**Macierz 4 tokenizery x 3 ziarna: 6,8e18 FLOPs** (z ramieniem 128k x 3: 8,7e18; 2 GB: x0,67; 4 GB: x1,33).
Zwracamy uwage: 128k ma mniej tokenow, ale WIECEJ FLOPs na przebieg (wieksze logity), czyli w tym rezimie
koszt na bajt rosnie (zgodne z `docs/rodzina-modeli.md`).

## 8. Wybor GPU: tylko odczyt cen (zadnej instancji nie startowano)

Odczyt: **2026-12-07, 18:05 CET** (pierwszy odczyt 17:53, ceny zmienily sie w ciagu minut: oferta 4x A100 PCIe w Estonii za 2,61 USD/h zniknela,
nastepna kosztuje 2,88), CLI `vastai` z kluczem konta Fabryki podanym jawnie `--api-key` (uwaga: domyslny plik klucza CLI
`~/.config/vastai/vast_api_key` moze wskazywac konto prywatne, wiec ZAWSZE podawaj `--api-key`).
Filtry: `reliability>=0.98 disk_space>=150 inet_down>=500 cuda_vers>=12.8 rentable=true verified=true` (dla 5090 `cuda_vers>=12.4` zwraca 0 ofert,
dlatego wszedzie 12.8), wyniki po cenie, hosty z Chin odrzucone po stronie klienta (pobieranie z Hugging Face moze nie dzialac); lista zwraca
maks. 64 oferty na zapytanie. Dane surowe (bez klucza): `artifacts/e005-smoke/offers_20261207.json`. **Konto Fabryki: kredyt $32,94** (`balance` 0, `credit` 32,94).

**Dwa modele przepustowosci (nie wiemy, ktory jest blizej prawdy, wiec pokazujemy oba):**
- **M1 (szczyt x MFU):** szczytowe bf16 dense wg producentow, z pamieci: H100 SXM 989, H100 NVL 835, A100 312, RTX 4090 165, RTX 5090 ok. 210, L40S 362 TFLOPS;
  MFU 0,28 dla H100, 0,35 dla reszty (maly model d=640 jest bardziej ograniczony pamiecia i narzutem niz duzy; publiczne wyniki nanoGPT/llm.c dla 124M
  to rzad 30-45% na A100/H100, z pamieci, niezweryfikowane). Wariant pesymistyczny: MFU x0,7 (koszt ok. +40%).
- **M2 (dlperf Vast):** przepustowosc proporcjonalna do `dlperf` na GPU z oferty, kotwica = czas A100 z M1. `dlperf` to wlasny benchmark Vast, bardzo niestabilny miedzy
  hostami (RTX 4090: 34,8 u jednego, 97,7 u drugiego; A100: 83-117) i stawia 4090 na poziomie A100 oraz 5090 na dwukrotnie wyzej, czego szczyty producentow
  nie potwierdzaja. Kolumna `total_flops` Vast NIE jest bf16 (H100 54, RTX 4090 81) i nie jest uzywana.
**Dolna kontrola na MPS (fp32, model 103M):** ok. 4 000 tok/s (196 s na 6 krokow), czyli ok. 46 h na jeden przebieg; Mac sluzy tylko do smoke.
Rozstrzygnie pomiar na instancji: `E005_PHASE=calib` (`bench_speed.py`, kilka minut, losowe tokeny, prawdziwe tok/s i prognoza godzin macierzy) PRZED oplaceniem danych.

Start 1,5 h liczony po cenie instancji (pobranie ok. 3 GB, czyszczenie, tokenizacja 4 tokenizerow, kompilacja, ewaluacje). Cena = `dph_total` + 200 GB x `storage_cost` / 730 h.
12 niezaleznych przebiegow = 1 przebieg na GPU, szeregowanie zachlanne: wiele GPU skraca czas zegarowy, nie zmienia kosztu. Pamiec: `run_all.sh` ustawia `--micro-bs`
8 (do 36 GB), 16 (40-60 GB), 32 (80 GB), dla 128k o polowe mniej (logity 8 x 2048 x 65 536 w fp32 + bf16 to ok. 6 GB).

| GPU x n, oferta (id, kraj) | $/h z dyskiem | niezaw. | siec down Mb/s | wall (h) M1 / M2 | koszt calosci M1 / M2 | +128k (x3) |
|---|---:|---:|---:|---:|---:|---:|
| A100 PCIe x2, 48181982 US | 1,14 | 0,993 | 671 | 10,2 / 10,9 | **$11,6 / $12,4** | +$2,8 |
| A100 SXM x4 / PCIe x4, 54822828 JP | 2,65 | 0,995 | 5 532 | 5,8 / 7,1 | **$15,5 / $18,9** | +$3,3 |
| A100 PCIe x1, 49317262 US (40 GB) | 0,65 | 0,987 | 2 013 | 18,7 / 19,5 | $12,2 / $12,7 | +$3,2 |
| L40S x2, 54298437 TW | 1,50 | 0,997 | 771 | 9,0 / 10,3 | $13,5 / $15,5 | +$3,2 |
| H100 SXM x1, 34930664 CZ | 2,47 | 0,996 | 931 | 8,3 / 6,0 | $20,5 / $14,8 | +$4,8 |
| RTX 4090 x4, 61820585 IT | 1,71 | 0,997 | 1 409 | 9,7 / 6,9 | $16,6 / $11,7 | +$4,0 |
| RTX 5090 x2, 59989323 US | 1,02 | 0,989 | 949 | 14,4 / 8,0 | $14,6 / $8,2 | +$3,7 |

(Pelna lista 33 ofert: `python -m model_ab.estimate --offers artifacts/e005-smoke/offers_20261207.json`; dopisek `--mfu-scale 0.7` daje wariant pesymistyczny.)

**Odczyt:** koszt calosci mieści się w $8-21 w obu modelach niezaleznie od klasy GPU, roznia sie czas zegarowy i ryzyko. Dla H100 koszt jest wyzszy w M1,
nizszy w M2 (niepewne), RTX 4090/5090 sa najtansze w M2 (niewiarygodny benchmark), a w M1 nie maja przewagi.

**Rekomendacja (minimalizacja zalu miedzy modelami): A100, 2 lub 4 sztuki, jeden przebieg na GPU.** 2x A100 PCIe (48181982, US): $11,6-12,4 przy 10-11 h zegarowo
(siec 671 Mb/s - najwolniejsze pobranie, niezawodnosc 0,993); 4x A100 (54822828, JP): $15,5-18,9 przy 6-7 h (siec 5,5 Gb/s). A100 nie jest "clearly worse" w zadnym modelu
(najtanszy w M1, w M2 co najwyzej ok. $4 wiecej niz 5090), ma 40-80 GB (spokojny `--micro-bs`), jest najlepiej przetestowanym celem dla bf16 i `torch.compile`.
Rozstrzygniecie: **pierwsze 5-10 minut na wynajetej instancji to `calib`**; jesli prognoza macierzy przekracza limit ($25), instancje niszczymy i bierzemy inna.
**Konto Fabryki ma $32,94**: macierz ($12-19) + ramie 128k ($3-5) + pilot P0 ($2) to $17-26, zapas $7-16. Proponowany limit **$25 na E-005** (decyzja Dario).
Ceny i dostepnosc odczytac ponownie bezposrednio przed startem.

## 9. Opcjonalnie 128k (ramie informacyjne)

Wiekszy slownik oznacza wieksza macierz embeddingow (tu 83,9 mln wobec 41,9 mln; razem 144,9 mln wobec 102,9 mln). **Nie wyrownujemy
parametrow** i nie twierdzimy parytetu: wyrownanie przez zmniejszenie d_model albo warstw zmieniloby tez cialo modelu i rozmylo
izolacje czynnika "tokenizer". Raportujemy: BPB per domena, FLOPs na bajt (wyzsze niz 64k, sekcja 7), parametry razem i bez embeddingow.
Odpowiedz na "czy 128k sie oplaca" daje reguła z `PROGI.md` (koszt na bajt), a E-005 dodaje tylko ramie jakosci przy
niewyrownanym koszcie. Koszt ramienia: +$3-5. Decyzja Dario: czy wlaczyc.

## 10. Harmonogram i etapy

1. **P0 (opcjonalny, ok. $2):** 1 tokenizer (nasz kandydat), 0,5 GB, LR {5e-4, 1e-3, 2e-3} - wybor LR zamrazany przed macierza.
2. **Zamrozenie** tego pliku (hipotezy, kontrasty, regula, LR, budzet, zrodla) i commit z data.
3. **Start pod:** `E005_PHASE=calib` (kilka minut, decyzja czy instancja jest warta kontynuacji), potem zbudowanie korpusu, kontrola rozlacznosci, tokenizacja, rownosc bajtow (`run_all.sh`, faza `data`).
4. **Macierz:** 4 tokenizery x 3 ziarna (+ opcjonalnie 128k), 1 przebieg na GPU, wznawialne (`ckpt.pt` co 500 krokow, znacznik `DONE`).
5. **Analiza** (`analyze.py`), paczka wynikow, odbior, zniszczenie instancji.
Plik z tokenizerem naszego kandydata: **placeholder** `tokenizers/ours-def64.json` = `artifacts/e004/tok/def64/tokenizer.json`,
do podmiany na kandydata wybranego regula E-004 (po recyklingu, jesli przyjety). Nazwy tokenizerow w `analyze.py`:
`ours-def64`, `ania-tok64k`, `slayer-v8`, `ours-nosuper64`, `ours-def128`.

## 11. Samozniszczenie instancji (mechanizm, bez klucza w plikach)

Zrodlo: dokumentacja Vast (`docs.vast.ai/guides/instances/docker-environment`): w kontenerze istnieja `CONTAINER_ID` i
`CONTAINER_API_KEY` (klucz instancyjny), polecenie `vastai destroy instance $CONTAINER_ID`; w sesjach SSH zmienne moga wymagac
eksportu do `/etc/environment`. `run_all.sh` (faza `deliver`):
- po spakowaniu wynikow (`e005-wyniki.tgz` bez wag) liczy sha256;
- **push:** `E005_DEST=user@host:/katalog` -> `scp` + weryfikacja sha256 po stronie odbiorcy (pod musi miec dostep SSH do hosta, np. do serwera Dario, nie do Maca za NAT);
- **pull:** bez `E005_DEST` czeka do `E005_ACK_TIMEOUT_MIN` (120) na plik `$E005_ROOT/RESULTS_ACK`, ktory Dario tworzy PO pobraniu i sprawdzeniu sha256;
- `E005_SELF_DESTRUCT=1` + potwierdzony odbior -> `vastai destroy instance`; brak potwierdzenia -> tylko `stop` (dane zostaja, ale **stop nadal nalicza oplate za dysk**), nigdy destroy bez odbioru;
- **preflight na starcie** (przy `E005_SELF_DESTRUCT=1`): sprawdza `CONTAINER_ID` i `CONTAINER_API_KEY` (w razie braku czyta je z `/proc/1/environ`), instaluje `vastai` (jest w `pod_requirements.txt`) i wykonuje odczytowe `vastai show instance`; blad = przerwanie PRZED platna praca, nie po macierzy;
- oczekiwanie na `RESULTS_ACK` jest **platne**: domyslne 120 min kosztuje ok. $2,3 (2x A100) do $5,3 (4x A100); skroc `E005_ACK_TIMEOUT_MIN` albo uzyj push;
- w kodzie i dokumentach nie ma zadnego klucza API.
**Otwarte:** dokad idzie paczka (serwer Dario / HF dataset / pull z Maca), i czy samozniszczenie ma byc wlaczone.

## 12. Etykieta instancji

`Dario | s-4b9d487a | tokenizer E-005 male modele | 2026-12-10` (data startu **do potwierdzenia**; przy innej dacie zmien ostatni czlon).

## 13. Wyniki smoke (lokalny Mac, MPS; to NIE sa wyniki E-005)

Korpus smoke = zestawy testowe repo (8,01 MB, 8 shardow, zbudowane tym samym `build_corpus.py`), 2 tokenizery (nasz def64, Ania tok64k) x 2 ziarna,
model 2 warstwy d=128, ctx 256, 8 192 tokenow na krok. Kontrole: bajty treningu rowne u obu tokenizerow (8 008 619), bajty evalu rowne w 5 domenach,
ta sama lista shardow i sha256 dla tego samego ziarna (`analyze.py`: "Rownosc bajtow: OK"); kroki 204 (nasz) vs 210 (Ania), bo Ania ma wiecej tokenow
(1,72 mln wobec 1,67 mln). Wazone BPB (`publiczne-rowne`) spada z ok. 3,8 na starcie do 2,79 (nasz) i 2,78 (Ania); roznica +0,0125 (+0,45%), przedzial
-0,05%..+0,93%, zgodny znak w obu ziarnach, przedzial obejmuje 0 = szum (to model 0,4M parametrow ciala na 8 MB: nie wolno tego czytac jako wynik).
Czulosc kontekstu w bajtach (`eval_bytes_ctx`, 1100 B): BPB prawie bez zmian, kolejnosc ta sama. Wznowienie z `ckpt.pt` po przerwaniu dziala.
Przepustowosc modelu docelowego (103M) na MPS: ok. 4 000 tok/s w fp32. Testy: `uv run --with torch pytest tests/test_model_ab.py` (14 przechodzi;
bez torcha 11 przechodzi, 3 pomijane). **Nie sprawdzono na CUDA:** `torch.compile`, bf16, `fused` AdamW i dobor `--micro-bs`.
