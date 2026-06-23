import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Wewnętrzne importy pakietu
from src.rule_extraction import extract_decision_rules
from src.rule_optimization import remove_exact_duplicates, filter_and_select_top_k, greedy_rule_selection, grid_search_rules
from src.rule_classifier import RuleClassifier

def run_detailed_pipeline(n_trees, X_train, y_train, X_test_df, y_test, features, class_labels, majority_class, param_grid=None):
    steps_data = []
    
    # --- Funkcja pomocnicza do zapisu PEŁNYCH metryk ---
    def record_step(rules, step_name):
        # Klasyfikator używa teraz dynamicznie wyliczonej klasy!
        clf = RuleClassifier(rules=rules, default_class=majority_class) 
        
        # 1. Pobranie statystyk wiedzy
        stats = clf.evaluate_knowledge_representation(X_test_df)
        
        # 2. Pobranie predykcji i metryk jakości
        y_pred = clf.predict(X_test_df)
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        
        return {
            "Liczba drzew": n_trees,
            "Etap": step_name,
            "Liczba reguł": stats.get("Liczba reguł", 0),
            "Średnia długość reguły": stats.get("Długość (Średnia)", 0.0),
            "Średnie wsparcie": stats.get("Wsparcie (Średnia)", 0.0),
            "Pokrycie testowe (%)": stats.get("Pokrycie testowe (%)", 0.0),
            
            "Dokładność (Accuracy)": round(accuracy * 100, 2),
            "Precyzja (Precision)": round(precision * 100, 2),
            "Recall": round(recall * 100, 2),
            "F1-score": round(f1 * 100, 2),
        }

    # =========================================================
    # KROK 0: Trenowanie i Ekstrakcja
    # =========================================================
    rf = RandomForestClassifier(n_estimators=n_trees, random_state=42, min_samples_leaf=5)
    rf.fit(X_train, y_train)
    
    raw_rules = []
    for tree in rf.estimators_:
        raw_rules.extend(extract_decision_rules(tree, class_labels))
        
    steps_data.append(record_step(raw_rules, "1. Surowe reguły"))
    print(f"Liczba surowych reguł: {len(raw_rules)}")
    # =========================================================
    # KROK 1: Usuwanie duplikatów
    # =========================================================
    rules_no_dup = remove_exact_duplicates(raw_rules)
    steps_data.append(record_step(rules_no_dup, "2. Po usunięciu duplikatów"))

    # =========================================================
    # KROK 2: Filtracja Top-K 
    # =========================================================
    
    #Grid Search
    best_params = grid_search_rules(rules_no_dup, X_train, y_train, majority_class, param_grid)
    
    
    rules_top_k = filter_and_select_top_k(rules_no_dup, **best_params, silent=True)
    steps_data.append(record_step(rules_top_k, f"3. Po Top-K"))
    #print(f"Łączna liczba reguł po Top-K: {len(rules_top_k)}")
    # =========================================================
    # KROK 3: Algorytm zachłanny (Greedy Covering)
    # =========================================================

    final_rules = greedy_rule_selection(rules_top_k, X_train, y_train)
    steps_data.append(record_step(final_rules, "4. Po Greedy"))

    # Opcjonalnie: Eksport reguł do pliku (odkomentuj, jeśli chcesz zapisać)
    #export_rules(final_rules, feature_names=features, print_top_n=1, save_rules=False, filename=f"final_rules_{n_trees}_trees.txt")
    
    return steps_data