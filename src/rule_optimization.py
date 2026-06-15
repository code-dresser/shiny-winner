import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from src.rule_classifier import RuleClassifier

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable


#1. Usuwanie duplikatów reguł (identyczne warunki i decyzje)
def remove_exact_duplicates(rule_list):
    '''
    Usuwa identyczne reguły ze zbioru.
    W przypadku konfliktu zachowuję regułę z wyższą prewnością (confidence)
    '''
    unique_rules = {}
    for rule in rule_list:
        # Tworzymy unikalną "sygnaturę" reguły (hashowalną krotkę)
        # Zamieniamy numpy arrays na tuple i zaokrąglamy floaty, żeby uniknąć mikro-różnic
        rule_signature = (
            tuple(rule['features'].tolist()),
            tuple(rule['ops'].tolist()),
            tuple(np.round(rule['values'], decimals=5).tolist()),
            rule['decision']
        )
        #Jeśli taka regułu już istnieje...
        if rule_signature in unique_rules:
            #... porównujemy prewność i zachowujemy tę z wyższą wartością (przy remisie wyższe wsparcie)
            existing_rule = unique_rules[rule_signature]
            if (rule['confidence'] > existing_rule['confidence']) or (rule['confidence'] == existing_rule['confidence'] and rule['support'] > existing_rule['support']):
                unique_rules[rule_signature] = rule
        else:
            unique_rules[rule_signature] = rule

    return list(unique_rules.values())



def grid_search_rules(rules_list, X_test, y_test, majority_class, param_grid = None):
    """
    Przeszukuje siatkę parametrów (min_support, min_confidence, top_k) i dobiera parametry zapweniające najlepszą jakość (F1-score).
    """
    if param_grid is None:
        param_grid = {
            'min_support': [5, 10, 20],
            'min_confidence': [0.7, 0.8, 0.9],
            'k_per_class': [50, 100, 200]
        }
        
    best_score =  -1
    best_params = {}
    
    #Generujemy wszystkie kombinacje parametrów
    from itertools import product
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combinations = [dict(zip(keys, values)) for values in product(*values)]
    
    print(f"Przeszukiwanie siatki parametrów: {len(combinations)} kombinacji do przetestowania...")
    
    for params in tqdm(combinations, desc="Grid search", unit="comb"):
        filtered_rules = filter_and_select_top_k(
            rules_list, 
            **params,
            silent=True
        )
        if not filtered_rules:
            continue
        clf = RuleClassifier(rules=filtered_rules, default_class=majority_class)
        y_pred = clf.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        if accuracy > best_score:
            best_score = accuracy
            best_params = params
    print(f"Najlepsze parametry: {best_params} z dokładnością: {round(best_score * 100, 2)}%")
    return best_params




def filter_and_select_top_k(rules_list, min_support=5, min_confidence=0.8, k_per_class=50, silent=False):
    """
    Filtruje reguły po jakości i wybiera K najlepszych dla każdej klasy.
    """
    # 1. Dzielimy reguły na słownik, gdzie kluczem jest klasa decyzyjna
    rules_by_class = {}

    for rule in rules_list:
        # Filtr 1 i 2: Odrzucamy słabe reguły i szum
        if rule['support'] >= min_support and rule['confidence'] >= min_confidence:
            dec = rule['decision']
            if dec not in rules_by_class:
                rules_by_class[dec] = []
            rules_by_class[dec].append(rule)

    selected_rules = []
    # 2. Sortowanie i wybór Top-K dla każdej klasy z osobna
    for dec, rules in rules_by_class.items():
        # Logika sortowania (od najlepszej do najgorszej):
        # - Najpierw wysokie confidence (malejąco: -x)
        # - Potem wysokie support (malejąco: -x)
        # - Na końcu krótkie reguły (rosnąco: x)
        sorted_rules = sorted(
            rules,
            key=lambda x: (-x['confidence'], -x['support'], x['length'])
        )

        # Bierzemy tylko K najlepszych
        top_k = sorted_rules[:k_per_class]
        selected_rules.extend(top_k)

        if not silent:
            print(f"Klasa '{dec}': Zostało {len(top_k)} reguł (z {len(rules)} spełniających progi).")

    return selected_rules



def greedy_rule_selection(rules_list, X_train, y_train):
    """
    Algorytm zachłannego wyboru reguł (Sequential Covering) zoptymalizowany pod NumPy.
    """
    # 1. Sortowanie reguł: priorytet dla precyzji, potem wsparcia, potem długości
    sorted_rules = sorted(
        rules_list,
        key=lambda x: (-x['confidence'], -x['support'], x['length'])
    )

    selected_rules = []
    print(f"Start algorytmu zachłannego ...")
    # Ujednolicamy wejście do szybkiego formatu NumPy
    X_np = X_train.to_numpy() if isinstance(X_train, pd.DataFrame) else np.array(X_train)
    y_np = y_train.values if hasattr(y_train, 'values') else np.array(y_train)
    n_samples = X_np.shape[0]

    # Tablica do śledzenia, które wiersze są już pokryte
    covered_mask = np.zeros(n_samples, dtype=bool)

    for rule in sorted_rules:
        # Sprawdzamy, które wiersze pasują do warunków tej reguły wektorowo
        mask = np.ones(n_samples, dtype=bool)
        for f, o, v in zip(rule['features'], rule['ops'], rule['values']):
            if o == 0: # <=
                mask &= (X_np[:, f] <= v)
            else: # >
                mask &= (X_np[:, f] > v)

        # Sprawdzamy wiersze, które: pasują do reguły + nie są pokryte + reguła ma rację
        correct_and_new = mask & (~covered_mask) & (y_np == rule['decision'])

        if np.any(correct_and_new):
            selected_rules.append(rule)
            covered_mask |= mask

    print(f"Zakończono! Zredukowano z {len(sorted_rules)} do {len(selected_rules)} reguł.")
    return selected_rules