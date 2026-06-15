import numpy as np

def extract_decision_rules(tree_model, class_names):
    '''
    Funkcja przechodzi przez strukturę drzewa i wyciąga reguły decyzyjne .
    '''
    tree_ = tree_model.tree_

    #Lista do przechowywania reguł
    extraced_rules = []

    def recurse(node, current_features, current_ops, current_values):
        #Sprawdzamy czy obecny węzeł NIE jest liściem (wartość -2 oznacza liść)
        if tree_.feature[node] != -2:
            #pobieramy index cechy i próg podziału
            feature_idx = tree_.feature[node]
            threshold = tree_.threshold[node]

            #Ścieżka w lewo (warunek: cecha <= próg)
            recurse(
                tree_.children_left[node],
                current_features + [feature_idx],
                current_ops + [0],
                current_values + [threshold])

            #Ścieżka w prawo (warunek: cecha > próg)
            recurse(
                tree_.children_right[node],
                current_features + [feature_idx],
                current_ops + [1],
                current_values + [threshold])

        else:
            #Jeśli to liść, dodajemy regułę do listy
            #Odczytujemy klasę jaka dominuje w tym liściu
            raw_values = tree_.value[node][0]
            class_idx = np.argmax(raw_values)
            decision = class_names[class_idx]


            #Odczytujemy 'wsparcie' (support) - ile próbek trafia do tego liścia
            support = tree_.n_node_samples[node]

            #Odporność na różne wersje scikit-learn
            #Niezależnie, czy raw_values to [0.33, 0.67] (suma 1), czy [330, 670] (suma 1000),
            # ten wzór zawsze prawidłowo zwróci 0.67 jako confidence.
            total_val = np.sum(raw_values)
            confidence = raw_values[class_idx] / total_val if total_val > 0 else 0.0 #Obliczamy pewność reguły (confidence) jako stosunek liczby próbek tej klasy do wszystkich próbek w liściu

            #Zapisujemy gotową regułę
            extraced_rules.append({
                "features" : np.array(current_features,dtype=int),
                "ops" : np.array(current_ops,dtype=float),
                "values" : np.array(current_values,dtype=float),
                "decision" : decision,
                "support" : support,
                "confidence" : confidence,
                "length" : len(current_features)
            })

    #Rozpoczynamy rekurencję od korzenia drzewa
    recurse(0, [], [], [])
    return extraced_rules