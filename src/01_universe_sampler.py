import pandas as pd
import numpy as np
from pathlib import Path

# --- KONFIGURACJA ---
RANDOM_SEED = 42
N_DECILES = 10
SAMPLES_PER_DECILE = 25
MIN_MARKET_VALUE = 1000.0

RAW_DATA_PATH = Path("data/raw/ishares_russell3000.csv")
PROCESSED_DATA_PATH = Path("data/processed/trading_universe.csv")

def clean_universe_data(df: pd.DataFrame, min_market_value: float = 1000.0) -> pd.DataFrame:
    df_clean = df[df['Asset Class'] == 'Equity'].copy()
    
    # Precyzyjne czyszczenie braków
    df_clean = df_clean.dropna(subset=['Ticker', 'Market Value'])
    df_clean = df_clean[df_clean['Ticker'] != '-']
    
    df_clean['Market Value'] = (
        df_clean['Market Value']
        .astype(str)
        .str.replace(',', '', regex=False)
        .astype(float)
    )
    
    df_clean = df_clean[df_clean['Market Value'] > min_market_value]
    
    df_clean = (
        df_clean.sort_values(by=['Ticker', 'Market Value'], ascending=[True, False])
        .drop_duplicates(subset=['Ticker'], keep='first')
    )
    
    return df_clean.reset_index(drop=True)

def get_stratified_tickers(df_clean: pd.DataFrame, seed: int = 42, n_deciles: int = 10, samples_per_decile: int = 25) -> tuple[list, pd.DataFrame]:
    np.random.seed(seed)
    df_sorted = df_clean.sort_values(by='Market Value', ascending=False).reset_index(drop=True)
    
    df_sorted['MV Decile'] = pd.qcut(
        df_sorted['Market Value'].rank(method='first', ascending=False), 
        q=n_deciles, 
        labels=False
    ) + 1
    
    sampled_df = df_sorted.groupby('MV Decile', group_keys=False).sample(
        n=samples_per_decile, 
        random_state=seed
    ).reset_index(drop=True)

    target_tickers = sampled_df['Ticker'].tolist()
    return target_tickers, sampled_df

def map_ticker_list_to_yahoo(tickers: list) -> list:
    # 1. Usuwamy kropki z tickerów (zamiana BRK.B -> BRKB)
    tickers_clean = [t.replace('.', '') for t in tickers]
    
    symbology_map = {
        'BRKB': 'BRK-B', 'BRKA': 'BRK-A',
        'BFB': 'BF-B', 'BFA': 'BF-A',
        'CRDB': 'CRD-B', 'CRDA': 'CRD-A',
        'HEIA': 'HEI-A', 'LENB': 'LEN-B',
        'MOGA': 'MOG-A', 'CWENA': 'CWEN-A',
        'UHALB': 'UHAL-B', 'JWA': 'JW-A', 
        'JWB': 'JW-B', 'GEFB': 'GEF-B',
        'GTLSB': 'GTLS-B'
    }
    # 2. Teraz mapujemy wyczyszczone tickery
    return [symbology_map.get(t, t) for t in tickers_clean]

def main():
    try:
        # 1. Wczytanie
        df_raw = pd.read_csv(RAW_DATA_PATH, skiprows=9)
        
        # 2. Rurociąg czyszczenia
        df_cleaned = clean_universe_data(df_raw, MIN_MARKET_VALUE)
        
        # 3. Stratyfikacja
        raw_tickers, universe_df = get_stratified_tickers(
            df_cleaned, 
            seed=RANDOM_SEED, 
            n_deciles=N_DECILES, 
            samples_per_decile=SAMPLES_PER_DECILE
        )
        
        # 4. Tłumaczenie na symbologię Yahoo
        yahoo_tickers = map_ticker_list_to_yahoo(raw_tickers)
        
        # Nadpisujemy wyczyszczoną listę w głównym DataFrame
        universe_df['Yahoo_Ticker'] = yahoo_tickers
        
        # Zapis do pliku
        PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        universe_df.to_csv(PROCESSED_DATA_PATH, index=False)
        
    except FileNotFoundError:
        print(f"BŁĄD: Nie znaleziono pliku {RAW_DATA_PATH}")

if __name__ == "__main__":
    main()