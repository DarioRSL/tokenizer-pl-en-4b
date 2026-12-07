# Przeglad literatury: co potwierdzono jako poprawiajace tokenizer BPE (dla naszego tokenizera)

Data przegladu: 2026-12-07. Zakres zawezony przez Dario: tylko metody, ktore mozemy zastosowac w kolejnych iteracjach NASZEGO tokenizera (SuperBPE w linii, slownik 64k do 128k, PL+EN+kod+agent, HF `tokenizers`). Bez przegladu cudzych modeli i bez teorii bez przelozenia na praktyke. Tylko publiczne zrodla.

## Jak czytac ten dokument

Kazda liczba ponizej pochodzi z tekstu, ktory faktycznie pobralem. Przy kazdej pozycji jest znacznik jakosci zrodla:

- **[H]** - przeczytana tresc strony (HTML arXiv albo strona pracy). Uwaga: strony czytal automatyczny streszczacz narzedzia pobierajacego, wiec drobne liczby mogly sie przekrecic; tam, gdzie zauwazylem sprzecznosc, pisze o niej wprost.
- **[A]** - tylko abstrakt (strona arXiv abs).
- **[S]** - tylko wynik wyszukiwania (fragment opisu), samej pracy nie otworzylem. Takich liczb nie traktuj jako pewnych.

Rozroznienie, ktore wraca w calym dokumencie: **kompresja** (ile bajtow na token, to mierzy konkurs w czwartek) to nie to samo co **jakosc modelu** (to liczy sie potem). Kazda pozycja mowi, ktorego z tych dwoch dotyczy.

## 1. Tabela zbiorcza

| # | Metoda | Dowod (zrodlo) | Dotyczy | Koszt u nas (HF tokenizers) | Rekomendacja |
|---|---|---|---|---|---|
| 1 | Udzial superwordow = punkt przejscia t (mamy 1/4, testujemy 3/8 i 1/2) | SuperBPE [H]: t=80k z 200k daje 6.63 B/tok, t=180k daje 6.09 B/tok, ale t=180k ma najlepsze wyniki zadan | kompresja kontra jakosc (ciagniecie w przeciwne strony) | zerowy, to parametr treningu | **przetestowac** przed czwartkiem, wybor finalny po jakosci |
| 2 | Limit dlugosci superworda i warianty superwordow (Boundless, Supra, Length-MAX) | SuperBPE [H]: limit 4 slow, "bez wplywu"; Faster Superword [H]: brak limitu; Length-MAX [H] i SupraTok [A] nie dla nas | kompresja | maly (limit) / duzy (inne metody) | limit: **wdrozyc** (tanio); reszte **pominac** |
| 3 | Biale znaki i nowa linia w superwordach | brak bezposredniego testu w literaturze; poszlaki: Faster Superword [H], Dagan [H], LLM-jp-4 [H] | jakosc (kod, agent) | maly | **przetestowac**, uzasadnienie tylko posrednie |
| 4 | Mieszanka danych tokenizera (notacje specjalistyczne) | TREX [A]: do 12%; Dagan [H]: mieszanka przesuwa kompresje o 5 do 6 pkt proc.; LLM-jp-4 [H]: siatka po held-out | kompresja | maly (skrypt probkowania) | **przetestowac** male siatki, 10 do 15% to hipoteza bez zrodla |
| 5 | Czyszczenie martwych tokenow (Picky, Scaffold, LiteToken) | Picky [H]: kompresja bez zmian, usuwa 2 do 11%; Scaffold [H]: +1.2 pkt proc. w zadaniach | jakosc, kompresja neutralna | maly (mamy) / duzy (Scaffold: krok w enkoderze) | "mamy"; Scaffold i LiteToken **pominac** |
| 6 | Pre-tokenizacja (regex) i token healing | Dagan [H]: brak pre-tokenizacji = -30% tokenow, ale HumanEval 18.8 kontra 22.8 | kompresja kontra jakosc | maly | regex **zostaje**; token healing **wdrozyc w ewaluacji** (po czwartku) |
| 7 | Cyfry pojedynczo kontra grupy po 3 | Singh i Strouse [A]; LLM-jp-4 [H] (bez liczb) | jakosc (arytmetyka) | zerowy | "mamy" (pojedynczo), zostaje; zmierzyc koszt na datach i IBAN |
| 8 | Rozmiar slownika i rodzina zagniezdzona | Tao [A]: optymalny slownik rosnie z mocą obliczeniowa; Dagan [H]: 32k do 256k bez wplywu na HumanEval (1.5B); Arnett [A] | jakosc i koszt | zerowy | "mamy" (rodzina); wybor rozmiaru **przetestowac** po czwartku |
| 9 | Metryki kontrolne i cel (Renyi, parity-aware) | Zouhar [A]: Renyi 0.78 kontra kompresja 0.32 (tlumaczenie maszynowe); Parity-aware BPE [S] | oba | maly (liczenie metryk) | Renyi **wdrozyc jako metryke**; parity-aware tylko jako pomysl |
| 10 | Regularyzacja przy treningu modelu (StochasTok, BPE-dropout) | StochasTok [S]: lepsze zadania na poziomie podslow, ICLR 2026 | jakosc modelu | zero po stronie tokenizera, praca w pipeline treningu | **przetestowac** przy treningu modelu |

## 2. Opis pozycji

### 1. Udzial superwordow i punkt przejscia t [H] (mamy, dodaje liczby)

**Co to jest.** SuperBPE (arXiv 2503.13423) uczy najpierw zwyklego BPE do rozmiaru t, a potem odblokowuje laczenie przez spacje. Im mniejsze t, tym wiecej miejsca w slowniku zajmuja superwordy.

**Dowod z pracy.** Slownik 200k. t=80k: 6.63 bajtow na token, +3.1 pkt proc. w zadaniach nad BPE. t=160k: 6.33. t=180k: 6.09 bajtow na token i **najlepszy wynik zadan** (srednia 39.8 -> 43.8, czyli +4.0, 25 z 30 zadan lepszych). BPE zwykle: 4.45 do 4.46. Przy t=80k okolo 120 tys. tokenow slownika to superwordy (praca mowi, ze liczba superwordow przy t mniejszym niz 80k trzyma sie okolo 120k), czyli ok. 60% slownika; przy t=180k to ok. 10% (moje rachunki na podstawie tekstu, praca nie podaje procentu).

**Co z tego dla nas.** Nasze 1/4, 3/8 i 1/2 leza pomiedzy tymi biegunami (ok. 10% a ok. 60%). Praca sama pokazuje, ze **maksimum kompresji (t=80k) i maksimum jakosci (t=180k) sa w roznych miejscach**. Na czwartek (kompresja) przesuwamy sie w strone wiekszego udzialu, ale po czwartku jakosc moze wskazywac mniejszy. Nie ma tam proby z kodem w roli glownej: SuperBPE traci 2.5 pkt na HumanEval i 6.4 pkt na LAMBADA (jedyna istotna strata) [H].

**Jak zmierzyc.** Seria udzialow na tym samym korpusie, bajty na token na zbiorze odlozonym per domena (nie tylko srednia), plus maly model proxy dla jakosci po czwartku.

**Rekomendacja.** Przetestowac przed czwartkiem (tanie). Decyzje o wersji finalnej uzaleznic od tego, czy konkurs liczy srednia po domenach, czy sume bajtow (patrz pozycja 4).

### 2. Limit dlugosci superworda i inne metody superwordow [H/A]

**SuperBPE [H]:** w dodatku A.1.2 ("Limit on the size of superword tokens") autorzy wymuszaja gorny limit 4 slow na token i pisza (wedlug streszczenia), ze nie mialo to zauwazalnego wplywu na kompresje i wyniki. **Faster Superword Tokenization** (arXiv 2604.05192, COLM 2026) [H] nie stosuje zadnego limitu w glownej metodzie; superwordy dluzsze powstaja z kolejnych scalen.

**BoundlessBPE** (arXiv 2504.00178) [A]: laczy dwa pelne pretokeny w superword, "do 15% wiecej bajtow na token" (jedyna liczba w abstrakcie).

**SupraTok** (arXiv 2508.11857, TACL 2026) [A]: kryterium PMI i filtrowanie entropii; deklaruje +1.8% kompresji nad oficjalnym SuperBPE przy slowniku 100k i 17.5% nad BPE. Filtrowanie entropii danych tokenizera podnosi wynik z 5.78 do 5.99 znaku na token (100k). Nie sprawdzalem, czy kod jest dostepny, ani czy da sie to odtworzyc w HF.

**Length-MAX** (arXiv 2511.20849) [H]: kryterium czestosc razy dlugosc, 14 do 18% mniej tokenow na znak niz BPE, ale: bez pre-tokenizacji, tylko angielski (FineWeb), do 1.3B, bez kodu, wlasny automat DFA. Podane w pracy 1.042 kontra 1.198 tokenow na znak przy 64k wyglada podejrzanie (powyzej 1.0), nie cytowalbym bez sprawdzenia jednostki.

**Ocena Twojej wytycznej (1): max 8 tokenow bazowych / 48 znakow.** Literatura nie ma liczb o 8 tokenach ani 48 znakach. Jedyny zmierzony limit to 4 slowa w SuperBPE, bez wplywu na wynik. 48 znakow to w polskim ok. 6 do 8 slow, czyli luzniej niz limit SuperBPE; praca nie pokazuje tez rozkladu dlugosci poza rysunkiem 9b (nie widzialem go). Wniosek: **limit jest bezpieczny i tani, ale konkretne liczby 8/48 nie maja zrodla**. Zmierzyc: ile superwordow w naszym slowniku zostaje ucietych przez limit i jak zmienia sie bajty na token.

**Rekomendacja.** Limit: wdrozyc i zmierzyc ubytek. Boundless, Supra, Length-MAX: pominac przed czwartkiem (inne algorytmy, koszt wdrozenia duzy, nie dla HF bez wlasnego kodu).

**Wazna uwaga o eksporcie do HF.** Faster Superword mowi wprost, ze eksport do formatu HF lub tiktoken tylko **przybliza** te modele; ok. jednej czwartej dokumentow zawiera supermerge, ktory eksport obsluguje inaczej [H]. U nas to dotyczy, bo wynik trzeba oddac jako tokenizer HF. **Obowiazkowa kontrola:** sprawdzic zgodnosc kodowania z naszym wlasnym enkoderem referencyjnym na probce dokumentow (round-trip i identycznosc sekwencji tokenow), zanim cokolwiek zlozymy.

### 3. Biale znaki, nowa linia, wciecia w superwordach [H] (Twoja wytyczna 2)

**Czego nie znalazlem.** Zadnej pracy, ktora bezposrednio testuje "superword przez nowa linie / wciecie / 2+ spacje". SuperBPE nie omawia nowych linii osobno (wyszukiwanie tekstu: brak trafien na "newline"). Tez nie znalazlem zrodla twierdzenia "Meister: tokeny nowa linia plus wciecie psuja modele"; nie cytuje go.

**Poszlaki.**
- Faster Superword [H]: tokeny nie przekraczaja granic pretokenow; pretoken bez litery (np. same biale znaki) **nie jest kandydatem** do supermerge i przerywa serie; regex trzyma razem ciagi bialych znakow konczace sie koncem linii. To jest implementacyjnie bliskie Twojej wytycznej.
- Dagan i in. [H] (arXiv 2402.01035): brak pre-tokenizacji (tryb Identity, w ktorym granice sa swobodne) daje najlepsza kompresje (kod: 0.69 wzgledem Llama, ok. 30% mniej tokenow), ale **najgorsze wyniki HumanEval (18.8% kontra 22.8% dla Llama)**, a bez token healingu model czesto nie umie wyprodukowac poprawnego kodu.
- LLM-jp-4 (arXiv 2610.19331) [H]: autorzy sprobowali tokenow w stylu SuperBPE przez spacje; pisza, ze "poprawily surowa kompresje", ale "pogorszyly wyniki zadan" w wstepnych eksperymentach, wiec odrzucili. Nie podaja liczb. Zachowuja powtorzone biale znaki i bajtowy fallback (256 tokenow).
- SuperBPE, dodatek C.3 [H]: pre-tokenizacja po bialych znakach nie naprawia w pelni zniekształcenia granicy promptu w kodzie i generowaniu z ograniczeniami.

**Wniosek.** Wytyczna (2) jest **rozsadna i spojna z poszlakami**, ale **nie ma bezposredniego dowodu**. Zakazanie superwordow z nowa linia i wcieciem to wlasciwie utrzymanie struktury linii/kodu, co zgadza sie z tym, co zalecaja inni, ale pisz w dokumentacji "zalozenie inzynierskie", nie "wynik literatury". Zmierzyc: kompresja na kodzie i JSON/YAML/PGN/G-code z regula i bez; koszt w bajtach na token.

**Rekomendacja.** Przetestowac (kontrolnie, jako ablacje).

### 4. Mieszanka danych tokenizera i ile danych [A/H] (Twoja wytyczna 3)

**Czego nie znalazlem.** Zadnego zrodla podajacego "10 do 15% danych na notacje specjalistyczne". Najblizsze trafienie dla LaTeX w mieszance to tokenizer indyjski (arXiv 2508.06533) [S] z LaTeX w korpusie, bez badania udzialu. **Wytyczna (3) to hipoteza robocza, nie wynik literatury.**

**Co literatura mowi o mieszance.**
- **TREX** (arXiv 2601.13588, EACL 2026) [A]: uczy male tokenizery proxy na losowych mieszankach, regresja przewiduje dobra mieszanke; tokenizery na przewidzianej mieszance "do 12%" lepsze w kompresji niz mieszanki Llama 3 i rowna. 19 jezykow. Rozmiar proxy nie podany w abstrakcie; nie czytalem pracy.
- **Dagan i in.** [H]: wiecej kodu w danych = lepsza kompresja kodu, wiecej wielojezycznych = lepsza kompresja wielojezyczna; **rowna mieszanka daje najlepsza srednia**; roznice miedzy mieszankami to okolo 5 do 6 pkt proc. kompresji per podzbior. Uzyli 70% kod, 30% angielski, 10 mld znakow.
- **LLM-jp-4** [H]: mieszanke dobrali **siatka** (grid search) pod kątem bajtow i znakow na token na zbiorze odlozonym; ok. 22 GB.
- **Hayase i in.** (arXiv 2407.16607) [S]: z listy scalen da sie odczytac mieszanke; dla Llama 3 ok. 48% nie-angielskiego i 30% kodu (fragment wyszukiwania).

**Ile danych wystarcza.** Dwa wyniki, ktore tylko pozornie sie klocą:
- SuperBPE, dodatek A.1.1 [H]: "dane powyzej ok. 10 MB nie zmieniaja efektywnosci kodowania" tokenizera (autorzy uczyli na 10 GB probce).
- "How Much is Enough?" (arXiv 2502.20273) [H]: dla angielskiego metryki wewnetrzne BPE wyplaszczaja sie ok. 120 do 150 GB, dla rosyjskiego ok. 200 GB (okolo 33% wiecej, "bogatsza morfologia"); praca **nie bada skladu mieszanki** i nie mierzy jakosci modelu.
Moja interpretacja (nie z pracy): pierwsza mierzy sama kompresje na tym samym rozkladzie, druga stabilnosc slownika. Dla notacji rzadkich, jak SMILES czy G-code, problemem jest nie "ile GB", tylko czy w probce jest dosc przykladow, by powstaly scalenia; to trzeba **zmierzyc u siebie**.

**Jak mierzyc i zalezność od konkursu.** Wynik zalezy od tego, czy ukryty benchmark usrednia bajty na token po domenach (wtedy rzadkie notacje waza tyle co polski), czy liczy sume bajtow (wtedy male domeny prawie nie waza). Nie wiemy, ktora wersja; zalozenie trzeba potwierdzic. Plan: siatka udzialow notacji (np. 0, 5, 10, 15, 20%) z malym slownikiem proxy, bajty na token per domena i srednia dwoma sposobami.

**Rekomendacja.** Przetestowac przed czwartkiem; 10 do 15% traktowac jako punkt startowy siatki, nie jako ustalenie.

### 5. Czyszczenie martwych tokenow: Picky, Scaffold, LiteToken [H] (mamy recykling)

- **Picky BPE** (arXiv 2409.04599) [H]: po kazdym scaleniu liczy IoS (czestosc pary podzielona przez wlasna czestosc tokenu); gdy IoS przekracza prog T (testowane 0.6 do 0.9), token jest usuwany podczas treningu. Usuwa okolo 2 do 11% unikalnych tokenow (EN-DE, slownik 8192); liczba tokenow w korpusie wzgledem zwyklego BPE: 0.992 i 0.989 (czyli minimalnie **lepsza** kompresja). Tylko tlumaczenie maszynowe, male modele, jezyki europejskie; COMET lepszy przynajmniej dla jednego progu w kazdym kierunku. Wlasnie to robimy przez recykling martwych tokenow-lisci.
- **Scaffold-BPE** (arXiv 2404.17808) [H]: ok. 6.07% slownika 32k to tokeny-rusztowania; po ich usunieciu srednia czestosc tokenow rosnie o 76% (32k), 69% (64k), 59% (128k). Modele 468M, 1.2B, 6.7B: srednio +1.1 do +1.25 pkt proc. w zadaniach rozumowania, TriviaQA +3.23. Kompresja praktycznie bez zmian (3.879 -> 3.889 bajtow na token na Pile). **Ale:** enkoder wymaga dodatkowego kroku (scaffolding, potem demolishing), czego `tokenizers` nie ma wbudowanego.
- **LiteToken** (arXiv 2602.04706) [H]: usuwa "reszty scalen" po treningu; ok. 5 do 10% slownika popularnych tokenizerow; **kompresja gorsza** o ok. 1.5 do 4.5% tokenow (zalezy od zbioru), plus maskowanie kolumn wyjscia przy generacji. Tylko angielski, brak testu z trenowaniem od zera.

**Co z tego dla nas.** Mamy najlepsza wersje (czyszczenie w trakcie treningu, bez zmiany enkodera). Scaffold i LiteToken **pominac**: Scaffold wymaga zmiany enkodera, LiteToken pogarsza kompresje (czyli akurat metryke konkursu).

**Rekomendacja.** Zostajemy przy swoim recyklingu; pominac Scaffold i LiteToken.

### 6. Pre-tokenizacja (regex) i token healing [H]

- Dagan i in. [H]: regex GPT-4 daje ok. 5% lepsza kompresje niz prostszy regex "Punct" bez istotnego kosztu jakosci; zalecaja regex GPT-4 dla wiekszosci zastosowan. Slownik 32k do 256k praktycznie nie zmienil wynikow HumanEval (1.5B; korelacja -0.13, p=0.87).
- Schmidt i in. (arXiv 2402.18376) [A]: pre-tokenizacja jest jednym z waznych wyborow; 64 modele 350M do 2.4B.
- **Problem granicy promptu / token healing:** prompt konczacy sie w polowie tokenu zaburza przewidywanie. Praca Phan i in. (arXiv 2410.09303, ICLR 2025) [S] podaje poprawke bez treningu ("lepsze o 18%" wg fragmentu wyszukiwania), ByteSampler (arXiv 2506.14123) [S] tez. **Superwordy zwiekszaja to ryzyko** (dluzszy token = wiekszy ulamek, ktory prompt moze uciac): SuperBPE sam o tym pisze w dodatku C.3 [H].
- Czego **nie sprawdzalem**: konkretne regexy Llama 3/4, Qwen3, DeepSeek V3, gpt-oss o200k, Gemma 3, Kimi K2. Wiemy tylko to, co mamy: o200k bez `\r\n` przy interpunkcji.

**Rekomendacja.** Regex zostaje, jak jest. Token healing wdrozyc **po stronie ewaluacji i inferencji** (nie w tokenizerze), po czwartku.

### 7. Cyfry [A/H] (mamy: pojedynczo)

Singh i Strouse (arXiv 2402.14903) [A]: dla GPT-3.5/GPT-4 (tokeny 1, 2, 3 cyfr) kierunek prawo-lewo (R2L) daje "znacznie lepsze" wyniki niz lewo-prawo; roznica **maleje ze skala modelu**. Brak procentow w abstrakcie. LLM-jp-4 [H] dzieli cyfry pojedynczo i pisze, ze poprawilo to matematyke (bez liczb). SuperBPE [H] uzywa grup po 3 od prawej strony (1000 -> 1 | 000).

Dla nas: pojedyncze cyfry "mamy"; wiemy, ze to kosztuje bajty na token na datach i IBAN (cyfra = 1 bajt = 1 token). Grupowanie po 3 z kierunkiem R2L to jedyna opcja z jakimkolwiek zrodlem, ale wygrywa tam, gdzie model jest duzy, a my mamy 4B. **Bez nowych danych: zostajemy.** Zmierzyc koszt na zbiorach "daty" i "IBAN".

### 8. Rozmiar slownika i rodzina 64k -> 96k -> 128k [A/H]

- Tao i in. (arXiv 2407.13623, NeurIPS 2024) [A]: optymalny slownik rosnie z budzetem obliczen; Llama2-70B powinna miec co najmniej 216k zamiast 32k; dla modeli 3B: 32k -> 43k podniosly ARC-Challenge z 29.1 do 32.0. Wnioski dla jakosci, nie dla konkursu bajtow na token.
- Ali i in. (arXiv 2310.08754) [A]: 24 modele 2.6B; wielojezyczny tokenizer dla pieciu najczestszych jezykow europejskich potrzebuje ok. 3 razy wiekszego slownika niz angielski; **fertility i parity nie zawsze przewiduja jakosc modelu**; angielski tokenizer w treningu wielojezycznym daje do 68% dodatkowych kosztow treningu.
- Arnett i in. (arXiv 2510.21909, NeurIPS 2025) [A]: ok. 7000 tokenizerow, 97 jezykow; samo zwiekszanie slownika nie zmniejsza roznic miedzy jezykami, ale **optymalny rozmiar per jezyk tak**; tokenizery z laczeniem przez spacje (superwordy) zmniejszaja nierownosci i poprawiaja kompresje.
- Petrov i in. (arXiv 2305.15425) [A]: ten sam tekst w roznych jezykach moze byc do 15 razy dluzszy w tokenach.
- Over-Tokenized Transformer (arXiv 2501.16975) [A]: rozdziela slownik wejsciowy od wyjsciowego, wejsciowy z wielotokenowymi n-gramami; zaleznosc logarytmiczno-liniowa straty od rozmiaru slownika wejsciowego. **Wymaga zmian w architekturze modelu**, nie w tokenizerze HF.
- Dagan [H]: 32k do 256k bez wplywu na HumanEval przy 1.5B.

**Co z tego dla nas.** Rodzina zagniezdzona zostaje; Over-Tokenized **pominac** (to praca o modelu, nie tokenizerze). Wybor 64k/96k/128k dla modelu 4B ustawiac po jakosci (rozmiar embeddingu rośnie z slownikiem), nie tylko po bajtach na token.

### 9. Metryki kontrolne i cel optymalizacji [A/S]

- **Rényi efficiency** (Zouhar i in., arXiv 2306.16842) [A]: w tlumaczeniu maszynowym efektywnosc Renyi (alfa=2.5) koreluje z BLEU na poziomie **0.78**, podczas gdy skompresowana dlugosc tylko -0.32. Tania do policzenia (rozklad tokenow na zbiorze odlozonym).
- **Goldman i in.** (arXiv 2403.06265) [A]: kompresja koreluje z jakoscia modelu, **mocniej dla zadan generacyjnych niz klasyfikacji i dla mniejszych modeli niz wiekszych**; powtorzono na tureckim. To wspiera nasz cel (kompresja ma sens dla modelu 4B).
- **Schmidt i in.** [A]: PathPiece (minimalna liczba tokenow) pokazuje, ze **mniej tokenow nie znaczy lepsze wyniki**; BPE jako inicjalizacja pomaga.
- **Yavuz, Meister, Pimentel** (arXiv 2609.19145) [A]: rozbiecie algorytm kontra cel; przy bitach na bajt dominuje **strategia wyszukiwania (od dolu, jak BPE)**, nie cel; BLiMP bez wzorca. Czyli: nie przechodzimy na Unigram.
- **Parity-aware BPE** (arXiv 2508.04796, ACL 2026) [S]: regula scalania celuje w jezyk z najgorsza kompresja, do 89% mniejszy wspolczynnik Giniego, "pomijalny" wplyw na ogolna kompresje. **Pomysl (moja ekstrapolacja, bez zrodla):** analogicznie po **domenach** zamiast jezykow, gdyby konkurs usredniał po domenach. Wymaga wlasnej petli treningowej, wiec zamiast tego tani zamiennik: wazenie danych (patrz pozycja 4).

**Rekomendacja.** Dodac Renyi (alfa=2.5) i wektor bajtow na token per domena do raportu; parity-aware tylko jako przesłanka do wazenia danych.

### 10. Regularyzacja przy treningu modelu [S]

- **StochasTok** (arXiv 2506.01687, ICLR 2026) [S]: losowo dzieli tokeny po tokenizacji (post-processing); poprawia zadania na poziomie podslow (liczenie znakow, podciagi, matematyka); dziala dla dowolnego tokenizera; mozna "doszczepic" w modelach wstepnie wytrenowanych. Praca kontrolna "Stochasticity in Tokenisation Improves Robustness" (arXiv 2604.16037) [S]: poprawia dokladnosc w zadaniach podslow, **ale nie jest jasne, czy daje odpornosc na alternatywne tokenizacje**.
- **BPE-dropout:** wspomniany w StochasTok jako poprzednik; **pracy nie czytalem** i nie podaje liczb.

**Co z tego dla nas.** Superwordy (dlugie tokeny) mogą osłabiac wglad modelu w znaki; StochasTok to lekka lata po stronie treningu, bez zmiany tokenizera. Nie wplywa na czwartek.

**Rekomendacja.** Przetestowac przy treningu modelu (po czwartku).

## 3. Top 5 do przetestowania przed czwartkiem (kompresja)

Wszystkie piec to tanie ablacje na zbiorze odlozonym; mierzymy: **bajty na token per domena** (ok. 35 domen: PL, EN, europejskie, kod, notacje), srednia po domenach i suma bajtow (dwie wersje), oraz liczbe tokenow na kontrolnych dokumentach.

1. **Seria udzialu superwordow** (pozycja 1): 1/4 (mamy), 3/8, 1/2 i jeden punkt kontrolny wyzej (np. 5/8). Cel: znalezc, gdzie krzywa kompresji sie wyplaszcza; SuperBPE pokazuje, ze t=80k daje 6.63 kontra 6.09 B/tok.
2. **Siatka mieszanki danych z notacjami** (pozycja 4): 0, 5, 10, 15, 20%; zmierzyc zysk na domenach notacji i strate na PL/EN. Odpowiada tez na pytanie o wytyczna (3).
3. **Limit superworda** (pozycja 2): 4 slowa (SuperBPE) kontra 8 tokenow bazowych/48 znakow kontra bez limitu; zmierzyc ubytek.
4. **Regula bialych znakow** (pozycja 3): superword przez nowa linie/wciecie/2+ spacje wlaczone kontra wylaczone; kompresja na kodzie, JSON/YAML, PGN, G-code. Przy okazji ocena, ile tracimy wzgledem celu jakosci.
5. **Koszt cyfr i regexu na danych strukturalnych** (pozycje 6 i 7): daty, IBAN, liczby; porownanie z grupami 3 cyfr tylko jako wartosc referencyjna.

**Obowiazkowa kontrola (nie ablacja):** round-trip i identycznosc sekwencji miedzy naszym enkoderem referencyjnym a eksportem do HF (patrz uwaga w pozycji 2), bo Faster Superword mowi, ze eksport jest przyblizeniem.

## 4. Kolejne iteracje (kolejnosc, po czwartku, jakosc modelu)

1. **Model proxy do wyboru udzialu superwordow.** SuperBPE pokazuje, ze najlepsza jakosc (t=180k) jest inna niz najlepsza kompresja (t=80k); na modelu 4B to rozstrzygnie zadanie, nie bajty. Najwazniejsze, bo to najwiekszy wplyw na jakosc.
2. **Token healing w ewaluacji i inferencji** (pozycja 6): superwordy zwiekszaja ryzyko granicy promptu; w kodzie i agencie widoczne od razu.
3. **Metryki Renyi i per-domena** jako stale kryterium wyboru miedzy kandydatami (pozycja 9).
4. **Rozmiar slownika 64k/96k/128k po jakosci** (pozycja 8), z uwzglednieniem embeddingu 4B.
5. **StochasTok przy treningu modelu** (pozycja 10), jesli superwordy oslabia zadania na poziomie znakow.
6. **Mieszanka danych wedlug celu** (wazenie po domenach) po poznaniu zasad konkursu (pozycja 4, 9).

## 5. Czego nie robic (z dowodem)

- **Nie przechodzic na Unigram.** Picky [H]: Unigram daje dluzsze tokeny, ale "znacznie gorsza" kompresje (CTC 1.143 kontra 1.000); Yavuz i in. [A]: strategia od dolu daje lepsze bity na bajt.
- **Nie usuwac pre-tokenizacji w calosci (tryb Identity).** Dagan [H]: -30% tokenow, ale HumanEval 18.8 kontra 22.8; bez token healingu model czesto nie produkuje poprawnego kodu.
- **Nie stosowac Scaffold-BPE ani LiteToken.** Scaffold: dodatkowy krok enkodera [H]; LiteToken: +1.5 do 4.5% tokenow [H], czyli gorzej w konkursie.
- **Nie grupowac cyfr po 3 bez dowodu na model.** Brak zrodla dowodzacego korzysci dla modelu naszej wielkosci; Singh i Strouse pokazuja, ze roznica maleje z rozmiarem [A].
- **Nie kopiowac Length-MAX i Over-Tokenized.** Pierwszy: tylko angielski bez kodu [H]; drugi: zmiana architektury modelu [A].
- **Nie traktowac kompresji jako jedynej miary jakosci.** Schmidt [A] i Ali [A] pokazuja, ze mniej tokenow lub lepsza fertility nie zawsze oznacza lepszy model; LLM-jp-4 [H] odrzucil superwordy przez spacje przy podobnym wniosku (bez liczb). Z drugiej strony Goldman [A] znajduje korelacje kompresji z jakoscia, mocniejsza dla generacji i malych modeli. Wniosek: oba prawdziwe, zalezy od ustawien; stad rozdzial Top 5 (czwartek) od Kolejnych iteracji (jakosc).
- **Nie powolywac sie na "Meister: nowa linia plus wciecie psuje modele".** Nie znalazlem zrodla tego twierdzenia; do ustalenia przez zespol.

## 6. Niezweryfikowane i nieprzebadane

- BPE-dropout (arXiv 1910.13267 z pamieci) - nie pobrany.
- Parity-aware BPE, MorphBPE (arXiv 2502.00894), StochasTok, Phan (2410.09303), ByteSampler, Hayase (2407.16607), "Stochasticity in Tokenisation" - tylko wyniki wyszukiwania [S]; liczby z nich traktowac jako wskazowki.
- Regexy Llama 3/4, Qwen3, DeepSeek V3, gpt-oss, Gemma 3, Kimi K2 - nie zbadane.
- Tokeny specjalne dla wywolan narzedzi i bajtowy fallback (poza informacja z LLM-jp-4, ze ma 256 tokenow fallbacku) - nie zbadane.
- Polski: Bielik v3 (arXiv 2604.10799) [H] wymienil tokenizer APT4 32k: Polish 1.62 kontra 3.22 slow na token w jednym tekscie (preambula Konstytucji), ale angielski gorszy (1.98 kontra 1.28) i spadki w niektorych testach (np. INCLUDE srednia 64.8 -> 53.92, Belebele 82.98 -> 77.41); algorytm i mieszanka nie sa opisane w pracy. To przyklad kompromisu PL kontra EN, nie metoda do przeniesienia. Tokenizer PLLuM nie zostal znaleziony.
- MorphBPE dla polskiego wymagalby analizatora morfologicznego; nie sprawdzalem, czy istnieje odpowiedni.
- Arxiv IDs z 2026 roku (np. 2604.05192, 2609.19145, 2610.19331) zwrocilo wyszukiwanie; otworzylem ich strony, ale to najnowsze prace i warto sprawdzic zawartosc samemu przy powolywaniu sie.
- Sprzecznosci w pobranych tekstach: LiteToken (perplexity Qwen-3-8B podane na dwa sposoby), Length-MAX (dwie wartosci rozmiaru korpusu, L_max 64 kontra 16).

## 7. Lista zrodel

Wszystkie publiczne, arXiv.

- SuperBPE: 2503.13423 (Liu i in., COLM 2025) [H]
- BoundlessBPE: 2504.00178 [A]
- Faster Superword Tokenization: 2604.05192 [H]
- SupraTok: 2508.11857 [A]
- Length-MAX Tokenizer: 2511.20849 [H]
- Scaffold-BPE: 2404.17808 [H]
- Picky BPE: 2409.04599 [H]
- LiteToken: 2602.04706 [H]
- Tokenization Is More Than Compression: 2402.18376 [A]
- Unpacking Tokenization: 2403.06265 [A]
- Tokenization and the Noiseless Channel: 2306.16842 [A]
- Objective vs. Search: 2609.19145 [A]
- Scaling Laws with Vocabulary: 2407.13623 [A]
- Over-Tokenized Transformer: 2501.16975 [A]
- Getting the most out of your tokenizer: 2402.01035 [H]
- Tokenization counts: 2402.14903 [A]
- Tokenizer Choice for LLM Training: 2310.08754 [A]
- Language Model Tokenizers Introduce Unfairness: 2305.15425 [A]
- Explaining and Mitigating Crosslingual Tokenizer Inequities: 2510.21909 [A]
- Parity-Aware BPE: 2508.04796 [S]
- MorphBPE: 2502.00894 [S]
- TREX: 2601.13588 [A]
- How Much is Enough?: 2502.20273 [H]
- Data Mixture Inference: 2407.16607 [S]
- The Art of Breaking Words (tokenizer indyjski): 2508.06533 [S]
- StochasTok: 2506.01687 [S]; Stochasticity in Tokenisation Improves Robustness: 2604.16037 [S]
- Exact Byte-Level Probabilities (token healing): 2410.09303 [S]; ByteSampler: 2506.14123 [S]
- LLM-jp-4 Technical Report: 2610.19331 [H]
- Bielik tokenizer (APT4): 2604.10799 [H]
