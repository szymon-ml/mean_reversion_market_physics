import pandas as pd
import numpy as np
import lightgbm as lgb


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


#equal weight portfolio (sprawdzenie wpływu survivorship bias)
def generate_survivor_benchmark(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tworzy benchmark Equal Weight dla wszystkich ocalałych spółek.
    Kompatybilny z funkcją calculate_portfolio_metrics.
    """
    bench_df = df[['ret_1d']].copy()
    
    bench_df['target_position'] = 1.0
    
    # FIX 1: Użyj .size() zamiast .count() dla 'ret_1d'. 
    # .size() liczy wiersze niezależnie od wartości NaN, zapobiegając dzieleniu przez zero.
    counts = bench_df.groupby(level='date')['target_position'].transform('size')
    bench_df['weight'] = 1.0 / counts
    
    # Przesunięcie wag (obliczane najpierw, aby użyć w turnoverze)
    bench_df['prev_weight'] = bench_df.groupby(level='ticker')['weight'].shift(1).fillna(0.0)
    
    # FIX 2: Zastąpienie diff(). Obliczenie różnicy bezpośrednio między obecną a poprzednią wagą 
    # poprawnie uwzględnia obrót z tytułu wejścia nowych spółek do portfela.
    bench_df['turnover'] = (bench_df['weight'] - bench_df['prev_weight']).abs()
    
    # Gross PnL
    bench_df['gross_pnl'] = bench_df['prev_weight'] * bench_df['ret_1d']

    # Usunięcie pierwszej daty
    first_date = bench_df.index.get_level_values('date').min()
    bench_df = bench_df.drop(first_date, level='date')
    
    return bench_df


def train_naive_mse_model(df: pd.DataFrame, splits: list, feature_cols: list, target_col: str = 'target_ret_5d'):
    # Inicjalizacja kolumny na predykcje out-of-sample (OOS)
    df = df.copy()
    df['pred_naive_mse'] = np.nan
    
    # Parametry dla modelu Naiwnego (Pointwise)
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'learning_rate': 0.005,
        'max_depth': 4, 
        'num_leaves': 15,
        'feature_fraction': 0.8,
        'verbose': -1,
        'random_state': 42,
        'n_jobs': -1
    }
    
    models = []
    
    for fold, (train_idx, test_idx) in enumerate(splits):
        X_train = df.iloc[train_idx][feature_cols]
        y_train = df.iloc[train_idx][target_col].copy()

        
        X_test = df.iloc[test_idx][feature_cols]
        y_test = df.iloc[test_idx][target_col]
        
        # 1. WINSORYZACJA IN-SAMPLE
        # Dynamiczne odcięcie skrajności na 1% i 99% centylu WYŁĄCZNIE na zbiorze treningowym.
        lower_bound = y_train.quantile(0.01)
        upper_bound = y_train.quantile(0.99)
        y_train = y_train.clip(lower=lower_bound, upper=upper_bound)
        
        n_train = len(train_idx)
        split_point = int(n_train * 0.8) # 80% na czysty trening

        sub_train_idx = train_idx[:split_point]
        val_idx = train_idx[split_point:] # Ostatnie 20% treningu jako walidacja

        # 2. STRUKTURY DANYCH LIGHTGBM
        train_data = lgb.Dataset(
        X_train.iloc[:split_point], 
        label=y_train.iloc[:split_point]
            )
        valid_data = lgb.Dataset(
            X_train.iloc[split_point:], 
            label=y_train.iloc[split_point:], 
            reference=train_data
            )
        
        
        # 3. TRENING Z EARLY STOPPING
        model = lgb.train(
            params,
            train_data,
            num_boost_round=1500,
            valid_sets=[train_data, valid_data],
            callbacks=[
                lgb.early_stopping(stopping_rounds=100, verbose=False),
                lgb.log_evaluation(period=0)
            ]
        )
        
        # 4. ZAPIS PREDYKCJ OOS
        preds = model.predict(X_test, num_iteration=model.best_iteration)
        df.iloc[test_idx, df.columns.get_loc('pred_naive_mse')] = preds
        
        models.append(model)
        print(f"Fold {fold + 1} zakończony. Optymalna liczba drzew: {model.best_iteration}")
        
    return df, models


def train_lambdarank_model(df: pd.DataFrame, splits: list, feature_cols: list, target_col: str = 'target_ret_5d'):
    # Zabezpieczenie integralności kros-sekcyjnej
    # LambdaRank wymusza fizyczne ułożenie wierszy w grupach (datach) jedna po drugiej.
    assert df.index.names == ['date', 'ticker'], "Błąd struktury: MultiIndex musi mieć format ['date', 'ticker']"
    df = df.sort_index(level=['date', 'ticker']).copy()
    
    df['pred_lambdarank'] = np.nan
    
    params = {
        'objective': 'lambdarank',
        'metric': 'ndcg',
        'ndcg_eval_at': [10, 25, 50], # Oceniamy precyzję rankingu na szczycie
        'boosting_type': 'gbdt',
        'learning_rate': 0.005,
        'max_depth': 4, 
        'num_leaves': 15,
        'feature_fraction': 0.8,
        'verbose': -1,
        'random_state': 42,
        'n_jobs': -1
    }
    
    models = []
    
    for fold, (train_idx, test_idx) in enumerate(splits):
        # Pobieramy pełne bloki
        fold_train = df.iloc[train_idx]
        fold_test = df.iloc[test_idx]
        
        # Podział chronologiczny 80/20 na właściwy trening i walidację (Early Stopping)
        n_train = len(fold_train)
        split_point = int(n_train * 0.8)
        
        sub_train = fold_train.iloc[:split_point]
        val_train = fold_train.iloc[split_point:]
        
        # 1. GENEROWANIE TABLIC GRUP (Wymóg LambdaRank)
        # Model musi wiedzieć, ile wierszy składa się na jedną sesję (query).
        group_train = sub_train.groupby(level='date').size().values
        group_val = val_train.groupby(level='date').size().values
        # Zbiór testowy nie potrzebuje struktury group do funkcji .predict()
        
        X_train_sub = sub_train[feature_cols]
        y_train_sub = sub_train[target_col].copy()
        
        X_val = val_train[feature_cols]
        y_val = val_train[target_col].copy()
        
        X_test = fold_test[feature_cols]
        # y_test nie jest potrzebne w fazie ewaluacji OOS przez sam model
        
        # 2. WINSORYZACJA IN-SAMPLE
        # Choć LambdaRank opiera się na kolejności (a nie dystansie kwadratowym),
        # zbytnie ekstrema mogą zaburzyć wyliczanie DCG (Discounted Cumulative Gain).
        # Utrzymujemy to dla absolutnej parytetowości z modelem Naiwnym.
        lower_bound = y_train_sub.quantile(0.01)
        upper_bound = y_train_sub.quantile(0.99)
        
        # Przycinamy serie danych
        y_train_sub = y_train_sub.clip(lower=lower_bound, upper=upper_bound)
        y_val = y_val.clip(lower=lower_bound, upper=upper_bound)

        # 3. KONWERSJA NA RELEVANCE SCORES (Wentyle 0-19)
        # Kluczowa zmiana: Operujemy bezpośrednio na serii y_train_sub/y_val, 
        # a nie na sub_train[target_col]
        y_train_sub = y_train_sub.groupby(level='date').transform(
            lambda x: pd.qcut(x, q=20, labels=False, duplicates='drop')
        ).fillna(0).astype(int)
        
        y_val = y_val.groupby(level='date').transform(
            lambda x: pd.qcut(x, q=20, labels=False, duplicates='drop')
        ).fillna(0).astype(int)


        # 3. STRUKTURY DANYCH LIGHTGBM Z PARAMETREM GROUP
        train_data = lgb.Dataset(X_train_sub, label=y_train_sub, group=group_train)
        valid_data = lgb.Dataset(X_val, label=y_val, reference=train_data, group=group_val)
        
        # 4. TRENING Z EARLY STOPPING (Optymalizacja pod NDCG)
        model = lgb.train(
            params,
            train_data,
            num_boost_round=1500,
            valid_sets=[train_data, valid_data],
            callbacks=[
                lgb.early_stopping(stopping_rounds=100, verbose=False),
                lgb.log_evaluation(period=0)
            ]
        )
        
        # 5. ZAPIS PREDYKCJ OOS
        preds = model.predict(X_test, num_iteration=model.best_iteration)
        df.iloc[test_idx, df.columns.get_loc('pred_lambdarank')] = preds
        
        models.append(model)
        print(f"Fold {fold + 1} zakończony. Optymalna liczba drzew: {model.best_iteration}")
        
    return df, models