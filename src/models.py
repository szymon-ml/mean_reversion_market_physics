def get_panel_walk_forward_splits(df: pd.DataFrame, train_years: int = 4, test_years: int = 1, embargo_days: int = 5):
    """
    Generuje indeksy (train, test) dla danych panelowych z rygorystycznym Embargo.
    Zamiast klas, zwraca prostą listę krotek kompatybilną z LightGBM / Sklearn.
    """
    # Zakładamy ok. 252 dni sesyjne w roku
    train_size = train_years * 252
    test_size = test_years * 252
    
    # Wyciągamy posortowane, unikalne daty z MultiIndexu
    unique_dates = df.index.get_level_values('date').unique().sort_values()
    
    # Prekalkulacja wektora dat dla szybkiego maskowania (optymalizacja wydajności)
    dates_array = df.index.get_level_values('date').values
    
    splits = []
    
    # max gdzie mozemy zaczac zeby miec pelen okres potem
    max_start_idx = len(unique_dates) - train_size - embargo_days - test_size
    
    for i in range(0, max_start_idx + 1, test_size):
        # 1. Definicja okien czasowych
        train_dates = unique_dates[i : i + train_size]
        # EMBARGO: przeskakujemy 5 dni sesyjnych, aby docelowy zwrot t+5 z końca zbioru 
        # treningowego nie pokrywał się z początkiem zbioru testowego.
        test_dates = unique_dates[i + train_size + embargo_days : i + train_size + embargo_days + test_size]
        
        # 2. Mapowanie dat na numeryczne indeksy wierszy macierzy (wymóg LightGBM/Sklearn)
        # Używamy wektoryzowanego np.isin, co eliminuje wolne iteracje w Pandas
        train_idx = np.where(np.isin(dates_array, train_dates))[0]
        test_idx = np.where(np.isin(dates_array, test_dates))[0]
        
        splits.append((train_idx, test_idx))
        
        # Opcjonalny print diagnostyczny (przydatne w Jupyterze)
        print(f"Fold: Train {train_dates[0].date()} to {train_dates[-1].date()} | "
              f"Test {test_dates[0].date()} to {test_dates[-1].date()} | "
              f"Gap: {embargo_days} days")
              
    return splits


