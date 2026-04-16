import pandas as pd
import matplotlib.pyplot as plt

def plot_portfolio_decile_exposure(port_df: pd.DataFrame, universe_csv_path: str = "trading_universe.csv"):
    """
    Wizualizuje strukturę portfela w przekroju decyli.
    Wymaga port_df z indeksem ['date', 'ticker'] i kolumną 'target_position'.
    """
    # 1. Wczytanie słownika decyli (zakładamy kolumny: 'ticker', 'Decile')
    universe_df = pd.read_csv(universe_csv_path)
    
    # 2. Filtracja tylko aktywnych pozycji
    active_mask = port_df['target_position'] > 0
    active_positions = port_df[active_mask].reset_index()
    
    # 3. Połączenie (Merge) z metadanymi
    merged = pd.merge(active_positions, universe_df[['Ticker', 'Decile']], on='ticker', how='left')
    
    if merged['Decile'].isna().any():
        print("Ostrzeżenie: Niektóre tickery z portfela nie mają przypisanego decyla w pliku CSV.")
    
    # 4. Agregacja wektoryzowana: ile pozycji z danego decyla przypada na każdy dzień
    # unstack() pivotuje strukturę do macierzy (Data x Decyle)
    daily_composition = merged.groupby(['date', 'Decile']).size().unstack(fill_value=0)
    
    # 5. Normalizacja do 100% kapitału (zakładając równe wagi)
    daily_composition_pct = daily_composition.div(daily_composition.sum(axis=1), axis=0)
    
    # --- RYSOWANIE WYKRESÓW ---
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    
    # Wykres A: Średni udział w całym okresie
    avg_exposure = daily_composition_pct.mean()
    avg_exposure.plot(kind='bar', ax=axes[0], color='tab:blue', edgecolor='black')
    axes[0].set_title('Średnia Ekspozycja Portfela na Decyle (MSE)')
    axes[0].set_xlabel('Decyl')
    axes[0].set_ylabel('Średni % Kapitału w Portfelu')
    axes[0].grid(axis='y', linestyle='--', alpha=0.7)
    
    # Wykres B: Obszarowy (Stacked Area) w czasie
    # Resampling miesięczny ('ME') wygładza szum jednodniowy na wykresie
    monthly_composition = daily_composition_pct.resample('ME').mean()
    monthly_composition.plot(kind='area', stacked=True, ax=axes[1], colormap='viridis', alpha=0.85)
    
    axes[1].set_title('Ewolucja Ekspozycji na Decyle w Czasie (Out-of-Sample)')
    axes[1].set_xlabel('Data')
    axes[1].set_ylabel('% Kapitału')
    axes[1].legend(title='Decyl', bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[1].margins(x=0)
    
    plt.tight_layout()
    plt.show()