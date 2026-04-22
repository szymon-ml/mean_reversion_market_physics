import pandas as pd
import numpy as np
from pathlib import Path

# --- KONFIGURACJA ---
MARKET_DATA_DIR = Path("data/market_data/daily_ohlcv")
PROCESSED_DIR = Path("data/processed")
PANEL_DATA_PATH = PROCESSED_DIR / "engineered_panel.parquet"

def load_and_combine_parquet(data_dir: Path) -> pd.DataFrame:
    dfs = []
    files = list(data_dir.glob("*.parquet"))
    
    if not files:
        raise ValueError(f"Brak plików .parquet w katalogu {data_dir}")
        
    for file in files:
        ticker = file.stem
        df = pd.read_parquet(file)
        df['ticker'] = ticker
        dfs.append(df)
        
    # Łączenie i ustawienie MultiIndexu: ['ticker', 'date'] optymalne dla obliczeń Time-Series
    panel_df = pd.concat(dfs, ignore_index=False)
    panel_df = panel_df.reset_index()
    panel_df['date'] = pd.to_datetime(panel_df['date'])
    panel_df = panel_df.set_index(['ticker', 'date']).sort_index()
    
    return panel_df

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    feat_df = df.copy()
    
    # 1. CECHY SZEREGÓW CZASOWYCH (Time-Series)
    # Wykorzystanie jednego obiektu groupby dla całego bloku zmniejsza narzut pamięciowy
    ts_grouper = feat_df.groupby('ticker')
    
    feat_df['ret_1d'] = ts_grouper['adj_close'].pct_change(1)
    feat_df['mom_5d'] = ts_grouper['adj_close'].pct_change(5)
    feat_df['mom_20d'] = ts_grouper['adj_close'].pct_change(20)
    feat_df['mom_60d'] = ts_grouper['adj_close'].pct_change(60)
    
    # Wektoryzacja okien przesuwnych z użyciem reset_index() na poziomie groupby
    sma_20 = ts_grouper['adj_close'].rolling(20).mean().reset_index(level=0, drop=True)
    feat_df['dist_sma_20'] = feat_df['adj_close'] / sma_20 - 1
    
    vol_sma_20 = ts_grouper['volume'].rolling(20).mean().reset_index(level=0, drop=True)
    feat_df['rel_vol_20'] = feat_df['volume'] / (vol_sma_20 + 1e-8)
    
    # === NOWE: Wektoryzowana kalkulacja Dollar Volume (ADV 20d) ===
    # Używamy close i volume do precyzyjnego oszacowania płynności w dolarach
    feat_df['dollar_volume'] = feat_df['close'] * feat_df['volume']
    feat_df['adv_20d'] = ts_grouper['dollar_volume'].rolling(20).median().reset_index(level=0, drop=True)
    # ==============================================================

    # TARGET: Zwrot z 5 dni roboczych (t do t+5)
    feat_df['target_ret_5d'] = ts_grouper['adj_close'].pct_change(5).shift(-5)
    
    feat_df = feat_df.replace([np.inf, -np.inf], np.nan)
    feat_df['vol_20d'] = ts_grouper['ret_1d'].rolling(20).std().reset_index(level=0, drop=True)
    
    # Zabezpieczenie kolumn dla Corwin-Schultz (muszą przetrwać czyszczenie)
    # Zostawiamy 'high' i 'low' nienaruszone - będą potrzebne w module portfolio/execution.
    
    # 2. KONTEKST RYNKOWY I CROSS-SECTIONAL Z-SCORING
    # Przepięcie indeksu na ['date', 'ticker'] do optymalizacji operacji kros-sekcyjnych
    feat_df = feat_df.swaplevel('ticker', 'date').sort_index()
    
    features_to_zscore = [
        'ret_1d', 'mom_5d', 'mom_20d', 'mom_60d', 
        'vol_20d', 'dist_sma_20', 'rel_vol_20'
    ]
    
    # Pełna wektoryzacja Z-Scoringu (eliminacja for-loop i .apply)
    cs_grouper = feat_df.groupby('date')[features_to_zscore]
    cross_mean = cs_grouper.transform('mean')
    cross_std = cs_grouper.transform('std')
    
    z_cols = [f"{f}_z" for f in features_to_zscore]
    feat_df[z_cols] = (feat_df[features_to_zscore] - cross_mean) / cross_std
    feat_df[z_cols] = feat_df[z_cols].fillna(0.0)

    # === NOWE: Twardy filtr płynności (odcięcie mikro-capów / zombie stocks) ===
    LIQUIDITY_THRESHOLD = 100_000  # 100k USD dziennego obrotu
    feat_df = feat_df[feat_df['adv_20d'] >= LIQUIDITY_THRESHOLD].copy()
    # Usuwamy kolumny pomocnicze, by nie wpadły jako cechy do modelu
    feat_df = feat_df.drop(columns=['dollar_volume', 'adv_20d'])
    
    # 3. CZYSZCZENIE
    feat_df = feat_df.dropna(subset=['target_ret_5d'])
    
    return feat_df

def main():
    print("1. Ładowanie plików Parquet...")
    panel_df = load_and_combine_parquet(MARKET_DATA_DIR)
    
    print("2. Generowanie cech i zmiennej celu...")
    engineered_df = create_features(panel_df)
    
    print("3. Zapis do pliku Parquet...")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    engineered_df.to_parquet(PANEL_DATA_PATH)
    
    print(f"Sukces. Wygenerowano: {len(engineered_df)} wierszy.")

if __name__ == "__main__":
    main()