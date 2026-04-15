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