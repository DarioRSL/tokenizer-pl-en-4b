# Propozycja kandydata 64k/128k i lista do krytyki zespolu

**Status: SZKIC, przed wynikami E-004.** Liczby kandydata dopiszemy po E-004. Plik ma sluzyc do
wtorkowej dyskusji w formule "kazdy podwaza teze".

## 1. Co kandydatka tok64k zrobila lepiej (z jej publicznej drabiny wariantow)

Zrodlo: https://github.com/slayerlabs/tokenizer/tree/main/Ania/tok64k, plik `results/bench2.md`
i manifesty `code/out/*_manifest.json`. Wszystkie warianty uczone na tej samej probce 2,5 GB.

| Wariant | Co zmienia | PL | EN | kod | agent |
|---|---|---:|---:|---:|---:|
| `clean0` | bez superwordow | 4,42 | 4,51 | 3,49 | 3,29 |
| `cleanw8` | 8 192 superwordow, tylko slowa | 4,59 | 5,07 | 3,53 | 3,40 |
| `cleanl16` (wybrany) | 16 384 superwordow w obrebie linii, z interpunkcja | 4,77 | 5,33 | 4,05 | 4,87 |

Odczyt: najwiekszy skok na kodzie i agencie daje przejscie do superwordow "w obrebie linii z
interpunkcja" (`": {"type": "`, `self.assertEqual(`). Ten skok miesza dwie zmiany naraz (zakres i
podwojenie liczby superwordow), wiec nie przypisujemy go jednej z nich.

Pozostale przewagi: probka 2,5 GB (my 300 MB), 11% danych agentowych, dekontaminacja 13-gramami,
parytet z llama.cpp (z wlasna lata), pomiar ok. 50 tokenizerow.

Dwie rzeczy autorka swiadomie odrzucila, mimo lepszej kompresji, z powodu szkod na modelach:
- **`\n` sklejone z wcieciem** (`lines16p`: kod 4,58 zamiast 4,05). Zrodlo, ktore cytuje (Meister,
  modele ok. 1,27B, 50/50 kod i matematyka): sklejanie nowej linii z wcieciem dalo 86,4% generacji z
  bledem wciec i MBPP 0,016 wobec 0,216 z wymuszona granica; sklejanie interpunkcji z nowa linia MBPP
  0,086 wobec 0,230. Pojedyncze lub trzy ziarna, model 1,27B, nie 4,2B.
- **Cyfry po 3 od prawej** (`cleanl16d3`: PL 4,93 zamiast 4,77). Uzasadnienie autorki to arytmetyka
  (blog Hugging Face o tokenizacji liczb). Tego zrodla nie udalo nam sie odczytac, liczb nie potwierdzamy.

Nasz przepis domyslny (docs/projekt-tokenizera.md) jest niezaleznie napisana wersja tych samych decyzji
projektowych: superwordy w obrebie linii, nowa linia osobno, cyfry pojedynczo, bez normalizera, 20% NFD.
Kod etapu 2 napisalismy od zera na podstawie SuperBPE (arXiv 2503.13423); z repo slayerlabs nic nie
kopiowalismy (brak licencji).

## 2. Co dodajemy, zeby moc wygrac uczciwie

| # | Element | Dlaczego moze pomoc | Jak sprawdzamy | Status |
|---|---|---|---|---|
| 1 | Rodzina zagniezdzona z superwordami: 64k jest prefiksem 128k | draft, destylacja i przeszczep tokenizera w rodzinie modeli; u tok64k superwordy 128K maja inne ID niz w 64K | koszt kompresji wersji zagniezdzonej wzgledem osobnej, z przedzialem | w E-004 |
| 2 | Recykling martwych tokenow: usuwamy nieuzywane na danych treningowych, wolne miejsca dostaja dalsze superwordy | tok64k ma 3 799 nieuzytych tokenow na zbiorze odlozonym Arka (v8: 3 073); to wiersze embeddingow bez treningu | regula z sekcji 4 projektu | zarejestrowane, w budowie |
| 3 | Wiecej danych | wplyw ilosci danych na superwordy nie byl mierzony; dla zwyklego BPE nasycenie widac szybko | os "1 GB" w E-004 | w E-004 |
| 4 | Statystyka i proces | przedzialy ufnosci, rozrzut probek, regula zamrozona przed pomiarem, zbior koncowy mierzony raz | prerejestracja (commity 84b2aed, be854c2, 37889de) | gotowe |

Definicja wygranej (sekcja 8 projektu, zapisana przed wynikami): ten sam rozmiar slownika, zbior
koncowy rozlaczny z danymi wszystkich porownywanych kandydatow, profil `publiczne-rowne`, przedzial 95%
roznicy w calosci powyzej zera, wszystkie bramki zaliczone. Remis statystyczny nazywamy remisem.

## 3. Lista do krytyki: nasze slabe punkty (prosimy o atak)

| Teza / decyzja | Dowod | Co by ja obalilo | Czego nie zmierzylismy |
|---|---|---|---|
| Nasz przepis jest co najmniej rowny tok64k | E-004 na zbiorze rozwojowym, potem zbior koncowy | przedzial roznicy na zbiorze koncowym calkowicie ponizej zera | jakosc modelu |
| Zagniezdzenie kosztuje malo | E-004 | koszt wiekszy niz roznica 64k vs 128k | czy rodzina modeli rzeczywiscie skorzysta (transplant, draft) |
| Recykling nie psuje tokenizera | bramki, rownowaznosc, determinizm | wzrost nieuzytych na zbiorze koncowym, porazka bramek | czy nowe superwordy sa uzyteczne dla modelu |
| 300 MB / 1 GB wystarcza | os danych w E-004 | wyrazny zysk 1 GB nad 300 MB (wtedy potrzeba 2,5 GB jak u tok64k) | probki 2,5 GB i wiecej |
| Zbior rozwojowy jest uczciwy | - | jest ogladany przez nas i strojony przez tok64k; to tylko zbior do wyboru | - |
| Agent | zbior dev z tych samych zrodel co trening | - | neutralny test agentowy (APIGen-MT jest NC, MCP wymaga uruchamiania cudzych serwerow) |
| Zgodnosc z llama.cpp | bramka "jeden regex" | brak pre-typu w llama.cpp dla naszego regexu | parytetu nie uruchamialismy; potrzebna wlasna lata jak u tok64k |
| Kompresja ma znaczenie | koszt obliczen na bajt (PROGI) | rho = 0,16 miedzy kompresja a wynikiem modelu (pomiar Kacpra) | test na malych modelach (BPB), wymaga GPU |
| Jedno ziarno | - | rozrzut miedzy ziarnami wiekszy niz roznice | rozrzut dla superwordow |

## 4. Czego nie twierdzimy

- Nie twierdzimy, ze lepsza kompresja da lepszy model.
- Nie przyjmujemy wariantow odrzuconych przez tok64k z powodow jakosciowych (sklejenie `\n` z wcieciem,
  cyfry po 3), dopoki ktos nie zmierzy ich na modelu. Raportujemy tylko ich koszt.
- Przeniesienie wynikow z modeli 1-1,45B na 4,2B to zalozenie.
