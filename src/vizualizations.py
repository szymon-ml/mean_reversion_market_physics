import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px

def plot_portfolio_decile_distribution(port_df: pd.DataFrame, universe_path: str = "trading_universe.csv", model_name: str = 'Model'):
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
    
    plt.title(f'Decylowy Udział Spółek w Portfelu: {model_name}', fontsize=14, pad=15)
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
def plot_moving_portfolio_decile_exposure(port_df: pd.DataFrame, universe_csv_path: str = "data/processed/trading_universe.csv"):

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


def plot_equity_curves(portfolio_results: dict):
    """
    Interaktywna wizualizacja krzywych kapitału.
    
    Parametry:
    - portfolio_results: dict w formacie {'Nazwa Strategii': port_ts}
      (port_ts musi zawierać index daty oraz kolumny 'cum_gross_ret' i 'cum_net_ret')
    """
    fig = go.Figure()
    
    # Paleta kolorów dla rozróżnienia modeli
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    for i, (model_name, df) in enumerate(portfolio_results.items()):
        color = colors[i % len(colors)]
        
        # Krzywa Netto (rzeczywista) - linia ciągła
        fig.add_trace(go.Scatter(
            x=df.index,
            y=df['cum_net_ret'],
            mode='lines',
            name=f'{model_name} (Net)',
            line=dict(color=color, width=2.5)
        ))
        
        # Krzywa Brutto (teoretyczna) - linia przerywana, domyślnie ukryta
        fig.add_trace(go.Scatter(
            x=df.index,
            y=df['cum_gross_ret'],
            mode='lines',
            name=f'{model_name} (Gross)',
            line=dict(color=color, dash='dot', width=1.5),
            visible='legendonly' # Ukrywa linię na starcie, kliknij w legendę by pokazać
        ))

    # Konfiguracja layoutu analitycznego
    fig.update_layout(
        #title='Portfolio Equity Curves: Cumulative Returns (OOS)',
        xaxis_title='Date',
        yaxis_title='Cumulative Return',
        yaxis=dict(tickformat='.1%'), # Formatowanie osi Y jako procenty
        hovermode='x unified',        # Linia pionowa pokazująca wartości wszystkich portfeli
        template='plotly_white',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        margin=dict(l=40, r=40, t=60, b=40)
    )
    
    fig.show()

# results_dict = {
#     'Naive MSE': metrics_mse,
#     'LambdaRank (Surowy)': metrics_lambdarank,
#     'Buy and Hold' : metrics_buy_and_hold,
#     # Tutaj w przyszłości dodasz: 'LambdaRank (Cost-Adjusted Target)': port_ts_new
# }

def plot_liquidity_vs_spread(panel_df: pd.DataFrame, sample_size: int = 10000):
    """
    Wizualizacja korelacji między płynnością, spreadem a zmiennością.
    """
    # Zakładam, że masz już kolumnę wyliczonego CS Spread w panel_df.
    # Jeśli nie, użyj wcześniej napisanej funkcji get_smoothed_cs_spread().
    
    df = panel_df.dropna(subset=['close', 'volume', 'cs_spread']).copy()
    
    # 1. Aproksymacja płynności (Dollar Volume z 20 dni)
    df['dollar_volume'] = df['close'] * df['volume']
    df['avg_dollar_vol_20d'] = df.groupby(level='ticker')['dollar_volume'].transform(lambda x: x.rolling(20).mean())
    
    # 2. Aproksymacja zmienności (jeśli nie masz w panelu gotowej kolumny vol_20d)
    if 'vol_20d' not in df.columns:
        df['ret_1d'] = df.groupby(level='ticker')['close'].pct_change()
        df['vol_20d'] = df.groupby(level='ticker')['ret_1d'].transform(lambda x: x.rolling(20).std() * np.sqrt(252))
        
    df = df.dropna(subset=['avg_dollar_vol_20d', 'vol_20d'])
    
    # Pobieranie losowej próbki dla czytelności wykresu (plotowanie 1M punktów zawiesi przeglądarkę)
    plot_df = df.sample(n=min(sample_size, len(df)), random_state=42)
    
    # Odrzucamy skrajne outliery dla czytelności osi
    vol_cap = plot_df['avg_dollar_vol_20d'].quantile(0.95)
    plot_df = plot_df[plot_df['avg_dollar_vol_20d'] <= vol_cap]

    fig = px.scatter(
        plot_df,
        x='avg_dollar_vol_20d',
        y='cs_spread',
        color='vol_20d',
        color_continuous_scale='viridis',
        title='Market Frictions: Liquidity vs. Bid-Ask Spread vs. Volatility',
        labels={
            'avg_dollar_vol_20d': 'Average 20d Dollar Volume (USD)',
            'cs_spread': 'Corwin-Schultz Spread',
            'vol_20d': 'Annualized 20d Volatility'
        },
        opacity=0.6
    )
    
    fig.update_layout(template='plotly_white')
    fig.show()


def plot_average_spread_per_decile(panel_df: pd.DataFrame, universe_path: str = "trading_universe.csv") -> pd.Series:
    """
    Oblicza i wizualizuje średni spread Corwina-Schultza dla każdego decyla kapitalizacji 
    w całym uniwersum rynkowym.
    """
    # 1. Załadowanie metadanych o uniwersum
    try:
        universe_df = pd.read_csv(universe_path)
    except FileNotFoundError:
        print(f"Błąd: Nie znaleziono pliku {universe_path}.")
        return pd.Series(dtype=float)
        
    # Standaryzacja nazwy kolumny do łączenia
    if 'Yahoo_Ticker' in universe_df.columns:
        universe_df = universe_df.rename(columns={'Yahoo_Ticker': 'ticker'})
        
    if 'MV Decile' not in universe_df.columns:
        print("Błąd: Brak kolumny 'MV Decile' w pliku uniwersum.")
        return pd.Series(dtype=float)

    # 2. Wyizolowanie wszystkich dostępnych spreadów z panelu (globalne uniwersum)
    if 'cs_spread' not in panel_df.columns:
        print("Błąd: Brak kolumny 'cs_spread' w przekazanym panel_df.")
        return pd.Series(dtype=float)
        
    # Reset indeksu, aby wyciągnąć 'ticker' z MultiIndeksu
    spread_df = panel_df[['cs_spread']].dropna().reset_index()
    
    # 3. Złączenie panelu z informacją o decylach
    merged_df = spread_df.merge(universe_df[['ticker', 'MV Decile']], on='ticker', how='inner')
    
    # 4. Konwersja na punkty bazowe (bps) dla czytelności i agregacja
    # 1% = 100 bps (np. 0.05 * 10000 = 500 bps)
    merged_df['cs_spread_bps'] = merged_df['cs_spread'] * 10000
    
    # Obliczamy średnią arytmetyczną spreadu dla każdego decyla
    decile_spread = merged_df.groupby('MV Decile')['cs_spread_bps'].mean().sort_index()
    
    # 5. Wizualizacja
    plt.figure(figsize=(10, 6))
    
    x_labels = decile_spread.index.astype(int).astype(str)
    sns.barplot(x=x_labels, y=decile_spread.values, palette='viridis')
    
    plt.title('Średni Spread Bid-Ask (Corwin-Schultz) wg Decyli Kapitalizacji', fontsize=14, pad=15)
    plt.xlabel('Decyl (1 = Mega Cap, 10 = Micro Cap)', fontsize=12)
    plt.ylabel('Średni Spread [bps]', fontsize=12)
    
    # Dodanie wartości liczbowych nad słupkami
    for i, v in enumerate(decile_spread.values):
        plt.text(i, v + (max(decile_spread.values) * 0.02), f"{v:.0f}", ha='center', fontsize=10)
        
    plt.ylim(0, max(decile_spread.values) * 1.15) # Zapas miejsca na etykiety
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    sns.despine()
    plt.tight_layout()
    plt.show()
    
    # Zwracamy surowe dane w razie potrzeby użycia ich gdzie indziej
    return decile_spread


def plot_pnl_waterfall(port_ts: pd.DataFrame, model_name: str):
    """
    Generuje wykres kaskadowy (Waterfall) demaskujący erozję zysków przez koszty transakcyjne.
    Wymaga zagregowanego port_ts z kolumnami: 'gross_pnl', 'trade_friction', 'net_pnl'.
    """
    # Agregacja absolutnych wartości (w ujęciu sumarycznym dla całego OOS)
    total_gross = port_ts['gross_pnl'].sum()
    total_friction = port_ts['trade_friction'].sum()
    total_net = port_ts['net_pnl'].sum()
    
    fig = go.Figure(go.Waterfall(
        name="20", orientation="v",
        measure=["relative", "relative", "total"],
        x=["Gross PnL<br>(Paper Profit)", "Transaction Costs<br>(Spread Drag)", "Net PnL<br>(Realized Profit)"],
        textposition="outside",
        text=[f"+{total_gross:.1%}", f"-{total_friction:.1%}", f"+{total_net:.1%}"],
        y=[total_gross, -total_friction, total_net],
        connector={"line": {"color": "rgb(63, 63, 63)"}},
        decreasing={"marker": {"color": "#EF553B"}}, # Czerwony dla kosztów
        increasing={"marker": {"color": "#00CC96"}}, # Zielony dla zysków
        totals={"marker": {"color": "#636EFA"}}      # Niebieski dla wyniku końcowego
    ))

    fig.update_layout(
        title=f"Alpha Erosion Analysis: {model_name} (Total Cumulative OOS)",
        showlegend=False,
        template='plotly_white',
        yaxis_title="Cumulative Return",
        yaxis=dict(tickformat='.0%'),
        margin=dict(t=60, b=40, l=40, r=40)
    )

    fig.show()