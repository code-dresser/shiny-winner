import numpy as np
from collections import Counter
import pandas as pd


class RuleClassifier():
    def __init__(self,rules,default_class):
        '''Inicjalizacja klasyfikatora
        :param rules: lista słowników z regułami decyzyjnymi (warunki + decyzja)
        :param default_class: klasa domyślna, gdy żadne reguły nie pasują
        '''
        self.rules = rules
        self.default_class = default_class



    def predict(self, X):
        '''
        Metoda przewidująca klasy.
        .
        '''
        # Konwersja na czystą macierz
        X_np = X.to_numpy() if isinstance(X, pd.DataFrame) else np.array(X)
        n_samples = X_np.shape[0]

        # Przygotowujemy listę na głosy dla każdego wiersza z osobna
        votes_per_row = [[] for _ in range(n_samples)]

        #Pętla idzie po regułach
        for rule in self.rules:

            # Tworzymy wektor logiczny dla wszystkich wierszy: [True, True, True...]
            # Na początku zakładamy, że wszystkie wiersze spełniają regułę
            mask = np.ones(n_samples, dtype=bool)

            # Sprawdzamy kolejne warunki reguły i "odcinamy" wiersze, które nie pasują
            for f, op, val in zip(rule['features'], rule['ops'], rule['values']):
                if op == 0:  # Operator <=
                    mask &= (X_np[:, f] <= val)
                else:        # Operator >
                    mask &= (X_np[:, f] > val)

            # W mask zostały tylko wartości True dla wierszy, które przeszły wszystkie warunki
            matched_indices = np.where(mask)[0]

            # Skoro wiemy, które wiersze spełniły regułę, wrzucamy jej decyzję do ich listy głosów
            decision = rule['decision']
            for idx in matched_indices:
                votes_per_row[idx].append(decision)

        # Podliczanie głosów dla poszczególnych wierszy
        predictions = []
        for votes in votes_per_row:
            if len(votes) > 0:
                most_common = Counter(votes).most_common(1)[0][0]
                predictions.append(most_common)
            else:
                predictions.append(self.default_class)

        return np.array(predictions)


    def evaluate_knowledge_representation(self, X_test=None):
        '''
        Zwraca statystyki dotyczące reprezentacji wiedzy w bazie reguł.
        Wykorzystuje wektoryzację NumPy do błyskawicznego obliczania pokrycia.
        '''
        if not self.rules:
            return {
                "Liczba reguł": 0,
                "Długość (Min)": 0, "Długość (Średnia)": 0.0, "Długość (Max)": 0,
                "Wsparcie (Min)": 0, "Wsparcie (Średnia)": 0.0, "Wsparcie (Max)": 0,
                "Pokrycie testowe (%)": 0.0
            }

        lengths = [r['length'] for r in self.rules]
        supports = [r['support'] for r in self.rules]

        stats = {
            "Liczba reguł": len(self.rules),
            "Długość (Min)": min(lengths),
            "Długość (Średnia)": round(float(np.mean(lengths)),2),
            "Długość (Max)": max(lengths),
            "Wsparcie (Min)": min(supports),
            "Wsparcie (Średnia)": round(float(np.mean(supports)),2),
            "Wsparcie (Max)": max(supports)
        }

        # Obliczanie pokrycia (Coverage) za pomocą macierzy
        if X_test is not None:
            X_np = X_test.to_numpy() if isinstance(X_test, pd.DataFrame) else np.array(X_test)
            n_samples = X_np.shape[0]

            # Globalna tablica pokrycia - na start żaden wiersz nie jest pokryty
            global_covered_mask = np.zeros(n_samples, dtype=bool)

            for rule in self.rules:
                # Sprawdzamy bieżącą regułę dla wszystkich wierszy naraz
                rule_mask = np.ones(n_samples, dtype=bool)

                for f, op, val in zip(rule['features'], rule['ops'], rule['values']):
                    if op == 0:  # <=
                        rule_mask &= (X_np[:, f] <= val)
                    else:        # >
                        rule_mask &= (X_np[:, f] > val)

                # Dodajemy pokryte wiersze do globalnej puli (Logiczne LUB / Bitwise OR)
                global_covered_mask |= rule_mask

                # Optymalizacja: jeśli już osiągnęliśmy 100% pokrycia, nie musimy sprawdzać reszty reguł!
                if np.all(global_covered_mask):
                    break

            # Zliczamy ile wierszy ma wartość True (czyli zostało pokrytych przez min. 1 regułę)
            covered_samples = np.sum(global_covered_mask)
            stats["Pokrycie testowe (%)"] = round((covered_samples / n_samples) * 100, 2)

        return stats

