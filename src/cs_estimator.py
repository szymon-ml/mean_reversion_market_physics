import numpy as np
import pandas as pd

def get_smoothed_cs_spread(panel_df: pd.DataFrame, smoothing_window: int = 21) -> pd.Series:
    """
    Oblicza i wygładza wektorowy spread Corwina-Schultza.
    """
    g = panel_df.groupby(level='ticker')
    
    # 1. Korekta o luki nocne (Overnight Jumps)
    prev_close = g['close'].shift(1)
    
    gap_up = panel_df['low'] > prev_close
    adj_up = np.where(gap_up, panel_df['low'] - prev_close, 0)
    
    gap_down = panel_df['high'] < prev_close
    adj_down = np.where(gap_down, prev_close - panel_df['high'], 0)
    
    # Twarda ochrona przed ujemnymi cenami u micro-capów
    adj_high = np.maximum(panel_df['high'] - adj_up + adj_down, 1e-6)
    adj_low = np.maximum(panel_df['low'] - adj_up + adj_down, 1e-6)
    
    # Ochrona przed log(1) -> 0 -> zerowym mianownikiem
    adj_low = np.where(adj_high == adj_low, adj_low - 1e-8, adj_low)
    
    # 2. Komponenty zmienności
    hl_sq = pd.Series(np.log(adj_high / adj_low) ** 2, index=panel_df.index)
    beta = hl_sq + hl_sq.groupby(level='ticker').shift(1)
    
    # Użycie transform zapobiega rozwaleniu kolejności MultiIndexu
    high_max2 = pd.Series(adj_high, index=panel_df.index).groupby(level='ticker').transform(lambda x: x.rolling(2).max())
    low_min2 = pd.Series(adj_low, index=panel_df.index).groupby(level='ticker').transform(lambda x: x.rolling(2).min())
    
    gamma = np.log(high_max2 / low_min2) ** 2
    
    # 3. Kalkulacja alpha
    den = np.sqrt(2) - 1
    alpha = (np.sqrt(beta) - np.sqrt(gamma)) / den
    alpha = np.maximum(alpha, 0) 
    
    raw_cs_spread = pd.Series(2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha)), index=panel_df.index)
    
    # 4. Wygładzanie (z zachowaniem indeksu)
    smooth_spread = raw_cs_spread.groupby(level='ticker').transform(
        lambda x: x.rolling(smoothing_window, min_periods=max(1, smoothing_window // 2)).mean()
    )
    
    # 5. Odcięcia rynkowe
    return smooth_spread.clip(lower=0.0001, upper=0.05).fillna(0.01)


def apply_transaction_costs(port_df: pd.DataFrame, panel_df: pd.DataFrame, commission_rate: float = 0.0000) -> pd.DataFrame:
    """
    Dokleja model kosztów transakcyjnych do istniejącego portfela.
    
    Parametry:
    - port_df: Panel portfela (musi zawierać 'turnover' i 'gross_pnl')
    - panel_df: Surowe dane (musi zawierać 'high', 'low', 'close')
    - commission_rate: Stała prowizja od obrotu (np. 0.0005 dla 5 bps).
    """
    # Kopia, by nie modyfikować stanu wejściowego
    port = port_df.copy()
    
    # Bezpośrednie mapowanie spreadu bazujące na identycznym MultiIndexie
    port['cs_spread'] = get_smoothed_cs_spread(panel_df)
    
    # Kalkulacja tarcia: obrót * (połowa spreadu dla bid-ask bounce + prowizja)
    port['trade_friction'] = port['turnover'] * ((port['cs_spread'] / 2) + commission_rate)
    
    # PnL po potrąceniu kosztów rolowania pozycji
    port['net_pnl'] = port['gross_pnl'] - port['trade_friction']
    
    return port