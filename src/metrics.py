import numpy as np
import pandas as pd

def evaluate_model(df, target_col, pred_col):
    # Usuwamy NaN
    temp_df = df.dropna(subset=[pred_col])
    
    rmse = np.sqrt(((temp_df[target_col] - temp_df[pred_col])**2).mean())
    mae = (temp_df[target_col] - temp_df[pred_col]).abs().mean()
    ic = temp_df[pred_col].corr(temp_df[target_col], method='spearman')
    hit_rate = (np.sign(temp_df[pred_col]) == np.sign(temp_df[target_col])).mean()
    
    # Naive Baseline (średnia)
    naive_rmse = np.sqrt(((temp_df[target_col] - temp_df[target_col].mean())**2).mean())
    
    print(f"--- Model Evaluation ---")
    print(f"RMSE: {rmse:.5f} (Naive: {naive_rmse:.5f})")
    print(f"MAE:  {mae:.5f}")
    print(f"IC:   {ic:.4f}")
    print(f"Hit Rate: {hit_rate:.2%}")

    return

def evaluate_ranking_model(df, target_col, pred_col):
    temp_df = df.dropna(subset=[pred_col])
    
    # 1. Rank IC (Spearman) - To jest Twój złoty standard
    ic = temp_df[pred_col].corr(temp_df[target_col], method='spearman')
    
    # 2. Daily IC - Czy model działa stabilnie każdego dnia?
    # Średnia z korelacji liczonych codziennie (zapobiega dominacji jednego okna)
    daily_ic = temp_df.groupby('date').apply(
        lambda x: x[pred_col].corr(x[target_col], method='spearman')
    ).mean()
    
    # 3. Top-25 Mean Return (Proxy dla portfela)
    # Sprawdzamy, ile średnio zarobiły spółki, które model uznał za 25 najlepszych
    def top_k_return(x, k=25):
        top_indices = x[pred_col].nlargest(k).index
        return x.loc[top_indices, target_col].mean()

    top_25_ret = temp_df.groupby('date').apply(top_k_return).mean()
    
    # 4. Benchmarking (Średni zwrot całego uniwersum)
    market_avg = temp_df.groupby('date')[target_col].mean().mean()

    print(f"--- Ranking Model Evaluation ---")
    print(f"Global Rank IC:    {ic:.4f}")
    print(f"Mean Daily IC:     {daily_ic:.4f}")
    print(f"Top 25 Avg Return: {top_25_ret:.4%}")
    print(f"Market Avg Return: {market_avg:.4%}")
    print(f"Alpha (Top25 - Mkt): {(top_25_ret - market_avg):.4%}")

def calculate_portfolio_metrics(port_df: pd.DataFrame) -> pd.DataFrame:
    """
    Agregacja wyników do szeregu czasowego z wyliczaniem metryk ryzyka (Gross).
    Zakładamy 252 dni sesyjne w roku dla annualizacji.
    """
    # 1. Agregacja dzienna
    port_ts = port_df.groupby(level='date').agg(
        gross_ret=('gross_pnl', 'sum'),
        daily_turnover=('turnover', 'sum'),
        active_positions=('target_position', 'sum')
    )
    
    # 2. Skumulowany zwrot i Drawdown
    port_ts['cum_gross_ret'] = (1 + port_ts['gross_ret']).cumprod() - 1
    
    # Max Drawdown: odległość bieżącego kapitału od dotychczasowego szczytu
    running_max = (1 + port_ts['cum_gross_ret']).cummax()
    port_ts['drawdown'] = (1 + port_ts['cum_gross_ret']) / running_max - 1
    max_dd = port_ts['drawdown'].min()
    
    # 3. Metryki Annualizowane (R_a, Vol_a, Sharpe)
    mean_ret = port_ts['gross_ret'].mean()
    std_ret = port_ts['gross_ret'].std()
    
    ann_ret = mean_ret * 252
    ann_vol = std_ret * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    
    # 4. Statystyki pomocnicze
    win_rate = (port_ts['gross_ret'] > 0).mean()
    
    # Print raportu (High ROI dla szybkiej diagnostyki)
    print(f"--- Portfolio Performance (Gross) ---")
    print(f"Annualized Return:    {ann_ret:.2%}")
    print(f"Annualized Vol:       {ann_vol:.2%}")
    print(f"Sharpe Ratio:         {sharpe:.2f}")
    print(f"Max Drawdown:         {max_dd:.2%}")
    print(f"Win Rate (Days):      {win_rate:.2%}")
    print(f"Avg Daily Turnover:   {port_ts['daily_turnover'].mean():.2%}")
    print(f"Avg Active Positions: {port_ts['active_positions'].mean():.1f}")
    
    return port_ts


def calculate_portfolio_metrics_updated(port_df: pd.DataFrame) -> pd.DataFrame:
    """
    Agregacja wyników OOS do szeregu czasowego z wyliczaniem metryk ryzyka.
    """
    # 1. Agregacja dzienna całego panelu
    port_ts = port_df.groupby(level='date').agg(
        gross_ret=('gross_pnl', 'sum'),
        daily_turnover=('turnover', 'sum'),
        active_positions=('target_position', 'sum')
    )
    
    # === KLUCZOWA POPRAWKA ===
    # Izolujemy tylko okres Out-of-Sample. Szukamy pierwszego dnia, 
    # w którym portfel miał otwarte pozycje, i ucinamy wszystko przed tą datą.
    if port_ts['active_positions'].max() == 0:
        raise ValueError("Portfel nigdy nie otworzył żadnej pozycji. Sprawdź sygnały.")
        
    first_active_date = port_ts[port_ts['active_positions'] > 0].index.min()
    port_ts = port_ts.loc[first_active_date:].copy()
    # =========================
    
    # 2. Skumulowany zwrot i Drawdown
    port_ts['cum_gross_ret'] = (1 + port_ts['gross_ret']).cumprod() - 1
    
    running_max = (1 + port_ts['cum_gross_ret']).cummax()
    port_ts['drawdown'] = (1 + port_ts['cum_gross_ret']) / running_max - 1
    max_dd = port_ts['drawdown'].min()
    
    # 3. Metryki Annualizowane
    mean_ret = port_ts['gross_ret'].mean()
    std_ret = port_ts['gross_ret'].std()
    
    ann_ret = mean_ret * 252
    ann_vol = std_ret * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    
    # 4. Statystyki pomocnicze
    win_rate = (port_ts['gross_ret'] > 0).mean()
    
    print(f"--- Portfolio Performance (Gross OOS) ---")
    print(f"OOS Period:           {port_ts.index.min().date()} to {port_ts.index.max().date()}")
    print(f"Annualized Return:    {ann_ret:.2%}")
    print(f"Annualized Vol:       {ann_vol:.2%}")
    print(f"Sharpe Ratio:         {sharpe:.2f}")
    print(f"Max Drawdown:         {max_dd:.2%}")
    print(f"Win Rate (Days):      {win_rate:.2%}")
    print(f"Avg Daily Turnover:   {port_ts['daily_turnover'].mean():.2%}")
    print(f"Avg Active Positions: {port_ts['active_positions'].mean():.1f}")
    
    return port_ts