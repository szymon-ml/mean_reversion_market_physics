import yfinance as yf
import pandas as pd
import time
import random
from pathlib import Path

# Opcjonalnie: from tqdm import tqdm (do wizualizacji paska postępu, zalecane)
# Jeśli masz, zmień pętlę na: for ticker in tqdm(tickers_to_download):

# --- KONFIGURACJA ---
START_DATE = "2011-01-01"
END_DATE = "2026-01-01"
# Maksymalna liczba prób pobrania dla jednego tickera
MAX_RETRIES = 3 

# Ścieżki
UNIVERSE_PATH = Path("data/processed/trading_universe.csv")
MARKET_DATA_DIR = Path("data/market_data/daily_ohlcv")

def fetch_and_save_data(ticker: str, save_dir: Path) -> bool:
    """
    Pobiera dane dla pojedynczego tickera i zapisuje jako plik Parquet.
    Zwraca True, jeśli operacja zakończyła się sukcesem.
    """
    file_path = save_dir / f"{ticker}.parquet"
    
    # Checkpoint: Jeśli plik istnieje, pomiń pobieranie (odporność na awarie rurociągu)
    if file_path.exists():
        return True

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            # Pobieranie danych z yfinance
            # Wyciszamy natywne printy z yfinance dla czystości logów
            df = yf.download(
                ticker, 
                start=START_DATE, 
                end=END_DATE, 
                progress=False, 
                auto_adjust=False # Krytyczne dla analizy płynności!
            )
            
            if df.empty:
                print(f"[{ticker}] Zwrócono puste dane.")
                return False
                
            # yfinance zwraca MultiIndex jeśli prosimy o jeden ticker w nowszych wersjach,
            # spłaszczamy kolumny dla bezpieczeństwa.
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
                
            # Czyszczenie nazw kolumn (standard: małe litery, brak spacji)
            df.columns = [col.lower().replace(' ', '_') for col in df.columns]
            df.index.name = 'date'
            
            # Zapis do wydajnego formatu analitycznego
            df.to_parquet(file_path)
            
            # Opóźnienie zapobiegające banowi IP (Jittering: 1.5 - 3.5 sekundy)
            time.sleep(random.uniform(1.5, 3.5))
            return True
            
        except Exception as e:
            print(f"[{ticker}] Próba {attempt}/{MAX_RETRIES} zakończona błędem: {e}")
            time.sleep(5) # Dłuższa pauza po błędzie przed ponowieniem
            
    return False

def main():
    if not UNIVERSE_PATH.exists():
        print(f"BŁĄD: Nie znaleziono {UNIVERSE_PATH}. Uruchom najpierw 01_universe_sampler.py")
        return
        
    # Utworzenie katalogu docelowego, jeśli nie istnieje
    MARKET_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Wczytanie uniwersum
    universe_df = pd.read_csv(UNIVERSE_PATH)
    
    # Musimy upewnić się, że kolumna z tickerami Yahoo istnieje
    if 'Yahoo_Ticker' not in universe_df.columns:
        print("BŁĄD: Brak kolumny 'Yahoo_Ticker'. Sprawdź proces stratyfikacji.")
        return
        
    tickers_to_download = universe_df['Yahoo_Ticker'].tolist()
    total_tickers = len(tickers_to_download)
    
    print(f"Rozpoczynam pobieranie danych dla {total_tickers} tickerów...")
    
    # 2. Pętla pobierająca
    failed_tickers = []
    
    for i, ticker in enumerate(tickers_to_download, 1):
        print(f"Pobieranie {i}/{total_tickers}: {ticker}")
        success = fetch_and_save_data(ticker, MARKET_DATA_DIR)
        
        if not success:
            failed_tickers.append(ticker)
            
    # 3. Podsumowanie i logowanie braków
    if failed_tickers:
        print("\nOSTRZEŻENIE: Nie udało się pobrać danych dla następujących tickerów:")
        print(", ".join(failed_tickers))
        # Zapis logu błędów do analizy (pomaga zidentyfikować wycofane z giełdy tickery)
        pd.Series(failed_tickers).to_csv(MARKET_DATA_DIR.parent / "failed_downloads.csv", index=False)
    else:
        print("\nPobieranie zakończone pełnym sukcesem.")

if __name__ == "__main__":
    main()
