import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def plot_portfolio_decile_distribution(port_df: pd.DataFrame, universe_path: str = "trading_universe.csv"):
    """
    Wizualizuje rozkład kapitalizacji (decyle) dla spółek wybranych do portfela.
    Wymaga przypisania indeksu wielopoziomowego (date, ticker) w port_df.
    """
    # 1. Załadowanie metadanych o uniwersum
    try:
        universe_df = pd.read_csv(universe_path)
    except FileNotFoundError:
        print(f"Błąd: Nie znaleziono pliku {universe_path}.")
        return
        
    # Standaryzacja nazwy kolumny do łączenia
    if 'Yahoo_Ticker' in universe_df.columns:
        universe_df = universe_df.rename(columns={'Yahoo_Ticker': 'ticker'})
        
    if 'MV Decile' not in universe_df.columns:
        print("Błąd: Brak kolumny 'MV Decile' w pliku uniwersum.")
        return

    # 2. Wyizolowanie dni, w których model utrzymywał pozycję (target_position == 1.0)
    # Używamy reset_index(), aby wyciągnąć 'ticker' z MultiIndeksu do zwykłej kolumny
    active_positions = port_df[port_df['target_position'] == 1.0].reset_index()
    
    # 3. Złączenie sygnałów portfela z informacją o decylach
    merged_df = active_positions.merge(universe_df[['ticker', 'MV Decile']], on='ticker', how='inner')
    
    # 4. Agregacja i kalkulacja procentowego udziału
    decile_distribution = merged_df['MV Decile'].value_counts(normalize=True).sort_index() * 100
    
    # 5. Wizualizacja
    plt.figure(figsize=(10, 6))
    
    # Konwersja indeksu na stringi, aby wymusić kategoryczną oś X w seaborn
    x_labels = decile_distribution.index.astype(int).astype(str)
    sns.barplot(x=x_labels, y=decile_distribution.values, palette='magma')
    
    plt.title('Dystrybucja Decylowa Spółek w Portfelu (Model Naiwny MSE)', fontsize=14, pad=15)
    plt.xlabel('Decyl (Zakładana konwencja: 1 = Mega Cap, 10 = Micro Cap)', fontsize=12)
    plt.ylabel('% udziału we wszystkich otwartych pozycjach OOS', fontsize=12)
    
    # Dodanie wartości liczbowych nad słupkami
    for i, v in enumerate(decile_distribution.values):
        plt.text(i, v + 0.5, f"{v:.1f}%", ha='center', fontsize=10)
        
    plt.ylim(0, max(decile_distribution.values) * 1.15) # Zapas miejsca na etykiety
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    sns.despine()
    plt.tight_layout()
    plt.show()
    
    return decile_distribution


#zmiana składu portfela w czasie ze wzgledu na decyle
def plot_moving_portfolio_decile_exposure(port_df: pd.DataFrame, universe_csv_path: str = "trading_universe.csv"):

    """
    Wizualizuje strukturę portfela w przekroju decyli.
    Wymaga port_df z indeksem ['date', 'ticker'] i kolumną 'target_position'.
    """
    # 1. Wczytanie słownika decyli (zakładamy kolumny: 'ticker', 'MV Decile')
    universe_df = pd.read_csv(universe_csv_path)
    
    # 2. Filtracja tylko aktywnych pozycji
    active_mask = port_df['target_position'] > 0
    active_positions = port_df[active_mask].reset_index()
    
    print("Kolumny w universe_df:", universe_df.columns.tolist())
    print("Kolumny w active_positions:", active_positions.columns.tolist())

    # 3. Połączenie (Merge) z metadanymi
    merged = pd.merge(active_positions, universe_df[['Yahoo_Ticker', 'MV Decile']], left_on='ticker', right_on='Yahoo_Ticker', how='left')
    
    print(merged)
    
    if merged['MV Decile'].isna().any():
        print("Ostrzeżenie: Niektóre tickery z portfela nie mają przypisanego decyla w pliku CSV.")
    
    # 4. Agregacja wektoryzowana: ile pozycji z danego decyla przypada na każdy dzień
    # unstack() pivotuje strukturę do macierzy (Data x Decyle)
    daily_composition = merged.groupby(['date', 'MV Decile']).size().unstack(fill_value=0)
    
    # 5. Normalizacja do 100% kapitału (zakładając równe wagi)
    daily_composition_pct = daily_composition.div(daily_composition.sum(axis=1), axis=0)

    # --- RYSOWANIE WYKRESU ---
    # Inicjalizacja pojedynczego wykresu zamiast siatki 1x2
    fig, ax = plt.subplots(figsize=(12, 6))

    # Resampling miesięczny ('ME') wygładza szum jednodniowy
    monthly_composition = daily_composition_pct.resample('ME').mean()

    # Rysowanie na obiekcie 'ax'
    monthly_composition.plot(
        kind='area', 
        stacked=True, 
        ax=ax, 
        colormap='viridis', 
        alpha=0.85
    )

    # Konfiguracja osi i etykiet
    ax.set_title('Ewolucja Ekspozycji na Decyle w Czasie (Out-of-Sample)')
    ax.set_xlabel('Data')
    ax.set_ylabel('% Kapitału')
    ax.legend(title='Decyl', bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.margins(x=0)

    
    plt.tight_layout()
    plt.show()


#feature importance modelu lambdarank
def plot_aggregated_importance(models, feature_cols, importance_type='gain'):
    """
    Agreguje i wizualizuje ważność cech ze wszystkich foldów.
    """
    importance_df = pd.DataFrame(index=feature_cols)
    
    for i, model in enumerate(models):
        # Pobieramy ważność dla danego modelu
        importance_df[f'fold_{i+1}'] = model.feature_importance(importance_type=importance_type)
    
    # Obliczamy średnią i odchylenie standardowe (miara stabilności cechy)
    importance_df['mean_importance'] = importance_df.mean(axis=1)
    importance_df['std_importance'] = importance_df.std(axis=1)
    importance_df = importance_df.sort_values(by='mean_importance', ascending=False)
    
    # Rysowanie
    plt.figure(figsize=(10, 6))
    sns.barplot(x=importance_df['mean_importance'], y=importance_df.index, palette='viridis')
    plt.title(f'Global Feature Importance ({importance_type.capitalize()}) - LambdaRank')
    plt.xlabel('Średni Zysk (Gain)')
    plt.ylabel('Cechy')
    plt.grid(axis='x', linestyle='--', alpha=0.6)
    plt.show()
    
    return importance_df