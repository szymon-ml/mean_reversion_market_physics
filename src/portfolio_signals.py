import pandas as pd
import numpy as np

def generate_portfolio_signals(df: pd.DataFrame, signal_col: str) -> pd.DataFrame:
    """
    Wektoryzowana konstrukcja portfela z histerezą i 5-dniowym rebalansowaniem.
    """
    # 1. Izolacja dni rebalansowania (co 5 dni handlowych)
    unique_dates = df.index.get_level_values('date').unique().sort_values()
    rebalance_dates = unique_dates[::5]
    
    port_df = df[['ret_1d', signal_col]].copy()
    is_rebalance = port_df.index.get_level_values('date').isin(rebalance_dates)
    
    # 2. Kros-sekcyjny Ranking (Tylko w dni rebalansowania)
    port_df['rank'] = np.nan
    port_df.loc[is_rebalance, 'rank'] = port_df.loc[is_rebalance].groupby(level='date')[signal_col].rank(ascending=False, method='first')
    
    # 3. Wektoryzowana Histereza (State Machine)
    # Zamiast iteracji wiersz-po-wierszu, używamy wektorów stanu i propagacji (forward-fill)
    port_df['target_position'] = np.nan
    valid_signal_mask = is_rebalance & port_df[signal_col].notna()
    
    # Warunki wejścia (Top 25) i wyjścia (Spadek poza Top 50)
    port_df.loc[valid_signal_mask & (port_df['rank'] <= 25), 'target_position'] = 1.0
    port_df.loc[valid_signal_mask & (port_df['rank'] > 50), 'target_position'] = 0.0
    
    # Utrzymanie pozycji pomiędzy rebalansami dla każdego tickera
    port_df['target_position'] = port_df.groupby(level='ticker')['target_position'].ffill().fillna(0.0)
    
    # 4. Alokacja Kapitału (Equal Weight: 4% na pozycję)
    port_df['weight'] = port_df['target_position'] * 0.04
    
    # 5. Obliczenie Obrótu (Turnover) i Zysków Brutto (Gross PnL)
    # Turnover powstaje tylko przy zmianie wagi
    port_df['turnover'] = port_df.groupby(level='ticker')['weight'].diff().abs().fillna(0.0)
    
    # Przesunięcie wagi o 1 dzień w przód (sygnał wygenerowany dzisiaj na zamknięciu zarabia na jutrzejszej sesji)
    port_df['prev_weight'] = port_df.groupby(level='ticker')['weight'].shift(1).fillna(0.0)
    port_df['gross_pnl'] = port_df['prev_weight'] * port_df['ret_1d']
    
    return port_df


def generate_portfolio_signals_nolev(df: pd.DataFrame, signal_col: str) -> pd.DataFrame:
    # 1. Izolacja dni rebalansowania
    unique_dates = df.index.get_level_values('date').unique().sort_values()
    rebalance_dates = unique_dates[::5]
    
    port_df = df[['ret_1d', signal_col]].copy()
    is_rebalance = port_df.index.get_level_values('date').isin(rebalance_dates)
    
    # 2. Kros-sekcyjny Ranking
    port_df['rank'] = np.nan
    port_df.loc[is_rebalance, 'rank'] = port_df.loc[is_rebalance].groupby(level='date')[signal_col].rank(ascending=False, method='first')
    
    # 3. Wektoryzowana Histereza (State Machine)
    port_df['target_position'] = np.nan
    valid_signal_mask = is_rebalance & port_df[signal_col].notna()
    
    port_df.loc[valid_signal_mask & (port_df['rank'] <= 25), 'target_position'] = 1.0
    port_df.loc[valid_signal_mask & (port_df['rank'] > 50), 'target_position'] = 0.0
    
    port_df['target_position'] = port_df.groupby(level='ticker')['target_position'].ffill().fillna(0.0)
    
    # 4. Alokacja Kapitału (Dynamic Equal Weight) - POPRAWKA
    # Zliczamy aktywne pozycje każdego dnia w kros-przekroju
    active_counts = port_df.groupby(level='date')['target_position'].transform('sum')
    
    # Dzielimy 100% kapitału przez liczbę aktywnych pozycji (zabezpieczenie przed dzieleniem przez 0)
    port_df['weight'] = np.where(
        active_counts > 0, 
        port_df['target_position'] / active_counts, 
        0.0
    )
    
    # 5. Obliczenie Obrótu i PnL
    port_df['turnover'] = port_df.groupby(level='ticker')['weight'].diff().abs().fillna(0.0)
    port_df['prev_weight'] = port_df.groupby(level='ticker')['weight'].shift(1).fillna(0.0)
    port_df['gross_pnl'] = port_df['prev_weight'] * port_df['ret_1d']
    
    return port_df