# ClearForest: Random Forest Rule Reduction & XAI

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-latest-orange.svg)](https://scikit-learn.org/)
[![SciPy](https://img.shields.io/badge/SciPy-Statistical_Tests-lightgrey.svg)](https://scipy.org/)

## 📖 O projekcie

Głównym celem tego projektu jest transformacja modelu "Czarnej Skrzynki" (ang. *Black-Box*), jakim jest klasyczny algorytm Lasu Losowego (Random Forest), w wysoce przejrzysty i interpretowalny system regułowy wpisujący się w paradygmat **Explainable AI (XAI)**.

Standardowy Las Losowy generuje dziesiątki tysięcy skomplikowanych reguł decyzyjnych, co uniemożliwia ich weryfikację przez człowieka. W ramach tego badawczego projektu zaimplementowano  *pipeline*, który drastycznie redukuje tę bazę wiedzy, zachowując jedynie kluczowe, uniwersalne wzorce. 

Analiza przeprowadzona na  niezależnych zbiorach danych udowodniła, że proces ten nie tylko **zmniejsza liczbę reguł o ponad 99%**, ale również statystycznie **poprawia jego jakość klasyfikacji** (dzięki skutecznej eliminacji szumu i zjawiska przeuczenia).

## ⚙️ Metodologia (Pipeline Redukcyjny)

Proces kompresji wiedzy składa się z 4 głównych etapów:

1. **Trenowanie i Ekstrakcja:** Budowa modelu Random Forest i wyciągnięcie surowych ścieżek decyzyjnych z poszczególnych drzew.
2. **Eliminacja Duplikatów:** Usunięcie identycznych logicznie reguł (z zachowaniem tych o najwyższej pewności/wsparciu).
3. **Filtracja Top-K:** Odrzucenie słabych reguł (poniżej minimalnych progów wsparcia i pewności) oraz wybór `N` najlepszych reguł dla każdej klasy decyzyjnej. Mechanizm ten chroni klasy mniejszościowe przed pominięciem.
4. **Greedy Rule Selection (Sequential Covering):** Zastosowanie algorytmu zachłannego, który iteracyjnie wybiera tylko te reguły, które poprawnie pokrywają nowe, jeszcze nieobsłużone przypadki w zbiorze treningowym.

## 🗂️ Przebadane Zbiory Danych

Aby dowieść uniwersalności algorytmu, rurociąg przetestowano na 6 klasycznych i zróżnicowanych zbiorach danych (m.in. z repozytorium UCI Machine Learning):
* **Breast Cancer** (Diagnostyka onkologiczna)
* **Car Evaluation** (Ocena stanu pojazdów)
* **House Votes** (Analiza głosowań politycznych)
* **Mushroom** (Klasyfikacja grzybów trujących/jadalnych)
* **Nursery** (Dane z rekrutacji do przedszkoli)
* **Tic-Tac-Toe** (Dane z gier logicznych)

## 📊 Wyniki i Analiza Statystyczna

Zestawienie wyników ze wszystkich zbiorów danych poddano nieparametrycznemu **Testowi Znakowanych Rang Wilcoxona** w celu weryfikacji istotności statystycznej. Pomiary i testy znajdują się w notatniku `statystyka.ipynb`.

### KRYTERIUM 1: Złożoność modelu (Liczba reguł)
* **Hipoteza:** Zredukowany model posiada statystycznie istotnie mniej reguł.
* **Wynik:** P-value bliskie zeru ($< 0.0001$).
* **Wniosek:** Osiągnięto radykalną kompresję, pozwalającą na szybką inspekcję bazy wiedzy przez domenowego eksperta.

### KRYTERIUM 2: Jakość klasyfikacji (F1-score / Accuracy)
* **Hipoteza:** Zredukowany model zachowuje lub posiada wyższą jakość predykcyjną.
* **Wynik:** Testy jednostronne wykazały statystycznie istotną poprawę (*P-value < 0.05*) obu metryk (wzrost mediany F1-score i Accuracy). 
* **Wniosek:** Wbrew intuicji, drastyczne obcięcie liczby reguł prowadzi do poprawy generalizacji modelu. Mechanizm odrzuca nadmiernie dopasowany "szum", zostawiając najsilniejsze wzorce decyzyjne.

## 📂 Struktura Repozytorium

* `reducted_breast_cancer.ipynb` - Eksperyment redukcji dla zbioru Breast Cancer.
* `reducted_cars.ipynb` - Eksperyment redukcji dla zbioru Cars.
* `reducted_house_votes.ipynb` - Eksperyment redukcji dla zbioru House Votes.
* `reducted_mushroom.ipynb` - Eksperyment redukcji dla zbioru Mushroom.
* `reducted_nursery.ipynb` - Eksperyment redukcji dla zbioru Nursery.
* `reducted_tic-tac-toe.ipynb` - Eksperyment redukcji dla zbioru Tic-Tac-Toe.
* `statystyka.ipynb` - Główny notatnik agregujący wyniki i przeprowadzający testy Wilcoxona.

## 🚀 Jak uruchomić?

Wymagane środowisko: Python 3.8+ oraz popularne biblioteki Data Science (`numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`).

1. Sklonuj repozytorium na dysk lokalny.
2. Zainstaluj wymagane pakiety.
3. Notatniki z przedrostkiem `reducted_*.ipynb` można uruchamiać niezależnie, aby prześledzić proces na wybranym zbiorze.
4. Notatnik `statystyka.ipynb` należy uruchomić na samym końcu, by wygenerować podsumowanie analityczne.

