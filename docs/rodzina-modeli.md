# Jeden tokenizer dla calej rodziny modeli: ile kosztuje wiekszy slownik

Pytanie: wybieramy jeden tokenizer PL/EN dla calej rodziny. Male modele (150M, 0,5B, 1B) maja byc "draft" do
dekodowania spekulatywnego, docelowy model to ok. 4,2B, a duze (20B, 120B) moga sluzyc do destylacji w dol.
Jaki rozmiar slownika (32k do 256k) ma sens dla wszystkich naraz?

Narzedzie: `uv run tokenizer-family-cost` (kod: `src/tokenizer_lab/family_cost.py`, testy: `tests/test_family_cost.py`).

## 1. Prosto: skad bierze sie koszt

Slownik to tabela: kazdy token ma swoj wiersz o dlugosci `d_model` (szerokosc modelu). Wiekszy slownik oznacza:

1. **Wiecej parametrow w embeddingach**: `V x d_model`. Jesli model ma dwie osobne tabele (wejsciowa i wyjsciowa, "untied"),
   to dwa razy tyle. Jesli dzieli jedna ("tied"), to raz.
2. **Dodatkowe obliczenia na kazdy token**: na koncu model liczy wynik dla kazdego tokenu ze slownika (logity), to
   `2 x d_model x V` operacji (FLOPs) na token.
3. **Wiecej pamieci na logity**: `tokeny x V x bajty`, np. 8192 tokeny x 128k x 4 B = 4 GiB na mikrobatch.

Ale jest tez zysk: lepsza kompresja. Jesli token to srednio wiecej bajtow tekstu (B/tok), ten sam tekst to mniej tokenow,
wiec mniej krokow treningu i inferencji. Dlatego prawdziwy koszt liczymy **na bajt tekstu**:
`FLOPs na token / (B/tok)`. Pytanie brzmi: czy zysk z kompresji przebija dodatkowy koszt logitow. Zalezy to od rozmiaru
modelu: w duzym modelu logity to ulamek procenta pracy, w malym to nawet 40%.

## 2. Zalozenia rachunku (wszystkie jawne)

- Cialo modelu (`N_cialo`) = wagi uwagi i MLP bez embeddingow, liczone ze wzoru z `config.json` (SwiGLU, GQA). Test
  sprawdza zgodnosc z publikowanymi liczbami: SmolLM2-135M daje 134,5M lacznie, Qwen2.5-0.5B ma 0,36B bez embeddingow,
  Llama-3-8B (untied) 8,03B.
- FLOPs na token w przod = `2 x N_cialo + 2 x d_model x V`. Lookup wejsciowy nie kosztuje FLOPs. Czlon uwagi zalezny od
  dlugosci kontekstu pomijamy: to zanizy koszt ciala, czyli **lekko zawyza udzial logitow** (przy dlugim kontekscie
  male modele wypadaja nieco lepiej niz w tabeli).
- Trening to ok. 3 razy przejscie w przod (6N zamiast 2N). **Udzial logitow w FLOPs jest ten sam dla 2N i dla 6N**, bo skala
  skraca sie w ulamku. Dla treningu zmienia sie tylko bezwzgledna liczba FLOPs.
- Krzywa B/tok(V) jest **argumentem** (`--bpt "32000:3.8,64000:4.2,..."`). Domyslnie uzywamy krzywej **syntetycznej**:
  +3% B/tok na kazde podwojenie slownika. **To zalozenie do zmierzenia, nie wynik pomiaru.** Zmierz ja tym repo (`tokenizer-eval`)
  na korpusie PL/EN i podstaw.
- Wymiary modeli "HIPOTEZA-4.2B" (d=3072, 36 warstw, d_ff=9216, GQA 24/8) i "HIPOTEZA-120B-gestki" (d=10240, 108 warstw) to
  **[niezweryfikowane] moje przyblizenia**, nie istniejace modele. Prawdziwy gpt-oss-120b to MoE (d=2880, 128 ekspertow),
  wiec nie nadaje sie do tego rachunku bez liczenia parametrow aktywnych; pominiety w siatce.
- Nie liczymy jakosci modelu, KV-cache, optymalizatora ani tego, ze rzadkie tokeny sa w treningu widziane rzadziej.

## 3. Wyniki: 64k vs 128k (krzywa syntetyczna +3% B/tok na podwojenie)

Embeddingi tied, o ile nie napisano inaczej. Dla modeli untied udzial parametrow jest okolo dwa razy wiekszy.

| model | embeddingi 64k | embeddingi 128k | udzial w parametrach 64k / 128k (tied) | udzial logitow w FLOPs 64k / 128k | koszt na bajt 128k wzgl. 64k | prog: min. przyrost B/tok na podwojenie |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M (d=576) | 37M | 74M | 25,8% / 41,0% | 25,8% / 41,0% | 1,221 | 25,8% |
| Qwen2.5-0.5B (d=896) | 57M | 115M | 13,8% / 24,3% | 13,8% / 24,3% | 1,105 | 13,8% |
| Llama-3.2-1B (d=2048) | 131M | 262M | 11,9% / 21,2% | 11,9% / 21,2% | 1,086 | 11,9% |
| HIPOTEZA-4.2B (d=3072) | 197M | 393M | 4,7% / 9,0% | 4,7% / 9,0% | 1,017 | 4,7% |
| Llama-3-8B (d=4096, untied w oryginale) | 262M | 524M | 3,6% / 7,0% (tied); 7,0% / 13,1% (untied) | 3,6% / 7,0% | 1,006 | 3,6% |
| Qwen2.5-14B (d=5120) | 328M | 655M | n/d | n/d | 0,994 | n/d |
| Qwen2.5-72B (d=8192, untied) | 524M | 1,05B | 0,7% / 1,5% (tied); 1,5% / 2,9% (untied) | 0,7% / 1,5% | 0,978 | 0,7% |
| HIPOTEZA-120B-gestki (d=10240) | 655M | 1,31B | 0,5% / 1,1% (tied) | 0,5% / 1,1% | 0,976 | 0,5% |

(n/d: nie wypisane w skrocie; pelna siatka 7 rozmiarow slownika x 7 modeli: `uv run tokenizer-family-cost`, a wszystkie modele: `--models all`.)

Jak to czytac: "koszt na bajt 1,221" znaczy, ze przy zalozonych +3% B/tok na podwojenie slownik 128k kosztuje w modelu 135M o 22% wiecej
obliczen na bajt tekstu niz 64k. "Prog" to ile musialby wynosic przyrost B/tok na podwojenie, zeby 128k sie wyrownalo z 64k.
Przy zalozeniu 3% duze modele (od ok. 14B wzwyz) wiekszy slownik splaca, male nie.

Wazna uwaga o kierunku: wiekszy slownik **zawsze** zwieksza liczbe parametrow embeddingow, nawet gdy FLOPs na bajt wychodza lepiej.
W malym modelu to zjada budzet parametrow, ktory mogl isc na warstwy.

## 4. Przeglad literatury i praktyki (z URL; czego nie moglem potwierdzic, jest oznaczone)

**(a) Dekodowanie spekulatywne.** Leviathan i in. 2023 (https://arxiv.org/abs/2211.17192) i Chen i in. 2023
(https://arxiv.org/abs/2302.01318): maly model proponuje tokeny, duzy je weryfikuje rownolegle, wynik ma ten sam rozklad co sam duzy
model. Abstrakty nie mowia nic o slowniku. Moja interpretacja algorytmu: test akceptacji porownuje prawdopodobienstwo tego
samego tokenu u obu modeli, wiec klasyczna wersja **zaklada wspolny slownik** [wniosek z algorytmu, nie z abstraktu]. Dla roznych
tokenizerow istnieje obejscie: "Universal Assisted Generation" (Intel Labs i Hugging Face, Transformers 4.46.0,
https://huggingface.co/blog/universal_assisted_generation) dekoduje tokeny draftu do tekstu i koduje ponownie tokenizerem docelowym.
Blog podaje przyspieszenie 1,5x-2,0x (szesc par modeli, po 100 przykladow), ale: tylko multinomial sampling (bez prawdziwego speculative
sampling), a dokumentacja Transformers radzi, by asystent byl wyraznie mniejszy i mial ten sam tokenizer
(https://huggingface.co/docs/transformers/en/assisted_decoding). **Wniosek: wspolny slownik draft/target to najprostsza i najlepsza droga.**

**(b) Destylacja miedzy roznymi tokenizerami.** Klasyczna destylacja logitow wymaga wspolnego slownika. Boizard i in.,
"Universal Logit Distillation loss" (https://arxiv.org/abs/2402.12030) proponuje strate opartą o optimal transport, ktora dziala
miedzy roznymi tokenizerami, ale to metoda "black box" na samych logitach; nie sprawdzalem w pelnym tekscie, ile jakosci traci wzgledem
destylacji na wspolnym slowniku [niezweryfikowane]. Podobna linia: Multi-Level Optimal Transport (https://arxiv.org/pdf/2412.14528),
tylko z abstraktu wyszukiwarki. Praktyczny wniosek: wspolny tokenizer pozwala uzyc zwyklej, prostszej destylacji; rozne tokenizery da sie
pogodzic, ale kosztem zlozonosci i prawdopodobnie jakosci.

**(c) Jak robia to rodziny modeli (z config.json, tabela nizej).** Qwen2.5: jeden tokenizer od 0,5B do 72B (vocab_size 151936 dla
0,5B-3B, 152064 dla 7B-72B; roznica to dopelnienie macierzy, nie inny slownik [moje przypuszczenie]). Llama 3: 128256 dla 8B i 70B.
SmolLM2: 49152 we wszystkich rozmiarach (135M, 360M, 1.7B). Gemma 3: slownik 262k wpisow (w Table 1 raportu podpisany "256k"),
we wszystkich rozmiarach; w modelu 1B embeddingi to 302M z 1000M parametrow, czyli ok. 30% (Gemma 3 Technical Report,
https://arxiv.org/abs/2503.19786, PDF). Rodziny wiec zwykle wybieraja **jeden slownik dla wszystkich rozmiarow**, a ich male modele
placa wysoki udzial embeddingow (Qwen2.5-0.5B: 27% przy tied, liczone przez narzedzie z 152k).

**(d) Tao i in. 2024, "Scaling Laws with Vocabulary" (https://arxiv.org/abs/2407.13623).** Wedlug abstraktu optymalny rozmiar slownika
**rosnie z budzetem obliczen/rozmiarem modelu**, a wiekszosc LLM uzywa slownikow za malych: dla Llama2-70B przewidziane optimum to co najmniej
216k wobec 32k w rzeczywistosci. Walidacja na modelach 3B: przy 2,3e21 FLOPs podniesienie slownika z 32k do 43k poprawilo ARC-Challenge z 29,1
do 32,0. **Dla rodziny z jednym slownikiem to znaczy kompromis**: slownik optymalny dla 120B jest za duzy dla 150M, a optymalny dla 150M za maly
dla 120B. Nie czytalem wzoru z pelnego tekstu [niezweryfikowane], wiec nie podaje liczb optimum dla 150M ani 4,2B.
Zauwaz, ze ta praca liczy optimum przy stalym budzecie obliczen i uwzglednia jakosc; nasz rachunek patrzy tylko na koszt FLOPs i parametry.

## 5. Tabela zrodlowa (config.json, pobrane 2026-12-07)

URL = `https://huggingface.co/<repo>/resolve/main/config.json`.

| model | d_model | warstwy | d_ff | glowy / KV | vocab_size | tied (HF) | URL |
|---|---:|---:|---:|---|---:|---|---|
| SmolLM2-135M | 576 | 30 | 1536 | 9 / 3 | 49152 | tak | https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/config.json |
| SmolLM2-360M | 960 | 32 | 2560 | 15 / 5 | 49152 | tak | https://huggingface.co/HuggingFaceTB/SmolLM2-360M/resolve/main/config.json |
| SmolLM2-1.7B | 2048 | 24 | 8192 | 32 / 32 | 49152 | tak | https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/resolve/main/config.json |
| Qwen2.5-0.5B | 896 | 24 | 4864 | 14 / 2 | 151936 | tak | https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/main/config.json |
| Qwen2.5-1.5B | 1536 | 28 | 8960 | 12 / 2 | 151936 | tak | https://huggingface.co/Qwen/Qwen2.5-1.5B/resolve/main/config.json |
| Qwen2.5-3B | 2048 | 36 | 11008 | 16 / 2 | 151936 | tak | https://huggingface.co/Qwen/Qwen2.5-3B/resolve/main/config.json |
| Qwen3-4B | 2560 | 36 | 9728 | 32 / 8 | 151936 | tak | https://huggingface.co/Qwen/Qwen3-4B/resolve/main/config.json |
| Qwen2.5-7B | 3584 | 28 | 18944 | 28 / 4 | 152064 | nie | https://huggingface.co/Qwen/Qwen2.5-7B/resolve/main/config.json |
| Qwen2.5-14B | 5120 | 48 | 13824 | 40 / 8 | 152064 | nie | https://huggingface.co/Qwen/Qwen2.5-14B/resolve/main/config.json |
| Qwen2.5-32B | 5120 | 64 | 27648 | 40 / 8 | 152064 | nie | https://huggingface.co/Qwen/Qwen2.5-32B/resolve/main/config.json |
| Qwen2.5-72B | 8192 | 80 | 29568 | 64 / 8 | 152064 | nie | https://huggingface.co/Qwen/Qwen2.5-72B/resolve/main/config.json |
| Llama-3.2-1B (kopia unsloth) | 2048 | 16 | 8192 | 32 / 8 | 128256 | tak | https://huggingface.co/unsloth/Llama-3.2-1B/resolve/main/config.json |
| Llama-3-8B (kopia NousResearch) | 4096 | 32 | 14336 | 32 / 8 | 128256 | nie | https://huggingface.co/NousResearch/Meta-Llama-3-8B/resolve/main/config.json |
| Llama-3-70B (kopia NousResearch) | 8192 | 80 | 28672 | 64 / 8 | 128256 | nie | https://huggingface.co/NousResearch/Meta-Llama-3-70B/resolve/main/config.json |
| gpt-oss-20b (MoE, poza siatka) | 2880 | 24 | 2880 | 64 / 8 | 201088 | nie | https://huggingface.co/openai/gpt-oss-20b/resolve/main/config.json |
| gpt-oss-120b (MoE, poza siatka) | 2880 | 36 | 2880 | 64 / 8 | 201088 | nie | https://huggingface.co/openai/gpt-oss-120b/resolve/main/config.json |
| Gemma 3 1B/4B | n/d | n/d | n/d | n/d | 262k | n/d | **[niezweryfikowane config]**: repo google/gemma-3-* jest gated (HTTP 401); dane tylko z raportu https://arxiv.org/abs/2503.19786 |
| HIPOTEZA-4.2B, HIPOTEZA-120B-gestki | patrz sekcja 2 | | | | | | **[niezweryfikowane]**: wymiary moje |

Kopie Llama (unsloth, NousResearch) uzylem zamiast gated repo Meta; zgodnosc z oryginalem to moje zalozenie, potwierdzone tym, ze
liczba parametrow wychodzi 8,03B dla 8B. Qwen2.5 ma male bias w warstwach QKV, pominiete (rzad promila).

## 6. Wnioski, ze zastrzezeniami

1. **Dla modelu 4,2B** 64k i 128k roznia sie kosztem o kilka procent: udzial embeddingow 4,7% vs 9,0% (tied) i koszt na bajt
   1,017 przy zalozonych +3%. Przy prawdziwym przyroscie B/tok powyzej ok. 4,7% na podwojenie 128k juz sie splaca. Czy tak jest dla PL, **trzeba zmierzyc**.
2. **Dla malych modeli draft (135M-1B)** wiekszy slownik jest drogi: udzial logitow 12-41% FLOPs. Ale draft ma sens tylko jesli
   dzieli slownik z targetem (punkt a), wiec to ten koszt placimy za prostote. Przy 64k draft 135M ma 26% parametrow w embeddingach, przy 128k 41%.
3. **Dla duzych modeli (>= 14B)** koszt slownika jest pomijalny (ponizej 3% parametrow), wiec dla nich wiekszy slownik jest prawie darmowy
   i zgodny z wynikiem Tao i in.
4. **Kompromis jednego slownika**: 64k jest tani dla malych i nadal rozsadny dla duzych; 128k kosztuje male modele, a zyskuje glownie
   duzym i na kompresji PL. Nie ma rozmiaru optymalnego dla wszystkich; wybor zalezy od tego, ktory model jest wazniejszy (tu 4,2B).
5. **Ograniczenia**: B/tok jest syntetyczne; wymiary 4,2B i 120B to hipotezy; pomijamy jakosc, kontekst i KV-cache; wyniki Tao i in. i ULD
   znam z abstraktow.

## 7. Co trzeba zmierzyc

- **B/tok(V) dla PL/EN na korpusie docelowym** dla 32k, 48k, 64k, 100k, 128k, 152k, 256k (`tokenizer-train` + `tokenizer-eval`) i podac
  do `--bpt`. To jedyna liczba, ktora rozstrzyga sprawe; krzywa syntetyczna jest tylko ilustracja.
- Faktyczna konfiguracja docelowego 4,2B (d_model, warstwy, tied czy untied), zamiast hipotezy.
- Akceptacje tokenow draft/target przy wspolnym slowniku (liczba tokenow na krok) w dekodowaniu spekulatywnym.
- Jakosc (loss/benchmarki) 64k vs 128k na malej skali, bo rachunek FLOPs jej nie widzi (liczba nieuczonych rzadkich tokenow rosnie ze slownikiem).
