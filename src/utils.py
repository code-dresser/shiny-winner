def export_rules(rules_list, feature_names, category_mapping=None, print_top_n=5, save_rules=False, filename="extracted_rules.txt"):
    """
    Formatuje reguły decyzyjne do czytelnego formatu, odkodowuje wartości i opcjonalnie zapisuje.
    """
    if not rules_list:
        print("Brak reguł do eksportu!")
        return

    sorted_rules = sorted(
        rules_list, 
        key=lambda x: (x['decision'], -x['confidence'], -x['support'])
    )
    
    formatted_rules = []
    
    for i, rule in enumerate(sorted_rules):
        conditions = []
        for f, op, val in zip(rule['features'], rule['ops'], rule['values']):
            feat = feature_names[f]
            
            if category_mapping is not None and f < len(category_mapping) and category_mapping[f] is not None:
                cat_list = category_mapping[f]
                if op == 0:
                    valid_indices = [idx for idx in range(len(cat_list)) if idx <= val]
                else:
                    valid_indices = [idx for idx in range(len(cat_list)) if idx > val]
                
                valid_cats = [cat_list[idx] for idx in valid_indices]
                invalid_cats = [cat_list[idx] for idx in range(len(cat_list)) if idx not in valid_indices]
                
                if len(valid_cats) == 1:
                    cond_str = f"{feat} = '{valid_cats[0]}'"
                elif len(invalid_cats) == 1:
                    cond_str = f"{feat} != '{invalid_cats[0]}'"
                else:
                    cats_joined = " LUB ".join([f"'{c}'" for c in valid_cats])
                    cond_str = f"{feat} IN ({cats_joined})"
            else:
                operator = "<=" if op == 0 else ">"
                value = int(val) if float(val).is_integer() else round(float(val), 3)
                cond_str = f"{feat} {operator} {value}"
                
            conditions.append(cond_str)
            
        cond_str_full = " AND ".join(conditions)
        
        rule_str = (
            f"Reguła #{i+1}:\n"
            f"JEŚLI {cond_str_full}\n"
            f"TO DECYZJA = {rule['decision']}\n"
            f"[Wsparcie: {rule['support']} | Pewność: {rule['confidence']:.2f} | Długość: {rule['length']}]\n"
            f"{'-'*60}"
        )
        formatted_rules.append(rule_str)

    if save_rules:
        try:
            with open(filename, 'w', encoding='utf-8') as file:
                file.write(f"Łączna liczba reguł: {len(formatted_rules)}\n")
                file.write("="*60 + "\n\n")
                for r in formatted_rules:
                    file.write(r + "\n")
            print(f"Pomyślnie wyeksportowano {len(formatted_rules)} reguł do pliku: {filename}")
        except Exception as e:
            print(f"Błąd podczas zapisu do pliku: {e}")

    print(f"\n--- Przykładowe reguły z bazy (Top {print_top_n} dla pierwszych klas) ---")
    current_class = None
    displayed_for_class = 0
    for rule, rule_text in zip(sorted_rules, formatted_rules):
        if rule['decision'] != current_class:
            current_class = rule['decision']
            displayed_for_class = 0
            print(f"\n=== Klasa: {current_class} ===")
            
        if displayed_for_class < print_top_n:
            print(rule_text)
            displayed_for_class += 1
            
            
def inconsistency_analysis(grouped, number_to_show=5):
    """
    Analizuje i wyświetla rozkład decyzji w grupach niespójnych.
    
    Argumenty:
        grouped: Obiekt SeriesGroupBy (np. train_df.groupby(features)['class'])
        number_to_show: Maksymalna liczba szczegółowych przykładów do wyświetlenia
    """
    print("--- ANALIZA NIESPÓJNOŚCI (MCD) ---")
    inconsistent_count = 0
    shown_count = 0

    for attrs, decisions in grouped:
        unique_decisions = decisions.unique()
        
        # Sprawdzamy, czy grupa jest niespójna
        if len(unique_decisions) > 1:
            inconsistent_count += 1
            
            # Wyświetlamy szczegóły tylko jeśli nie przekroczyliśmy limitu
            if shown_count < number_to_show:
                counts = decisions.value_counts()
                dist_str = ", ".join([f"[{k}] = {v}" for k, v in counts.items()])
                
                # Wybór MCD (najczęstsza klasa)
                mcd_choice = decisions.mode()[0]
                
                print(f"{attrs} -> {dist_str} | WYBÓR MCD: [{mcd_choice}]")
                shown_count += 1
            
            # Opcjonalnie: informacja, że jest więcej przykładów (wypisana tylko raz)
            elif shown_count == number_to_show:
                print("... (dalsze szczegóły ukryte) ...")
                shown_count += 1 

    print(f"\nZnaleziono łącznie {inconsistent_count} niespójnych układów atrybutów.")