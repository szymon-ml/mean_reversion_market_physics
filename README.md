# Quantifying spread costs in machine learing model portfolios using econometric estimators.

LinkedIn article explaining key takeaways and analysis purpose: [in progress](https://www.linkedin.com/in/szymon-kot/)

## Project overview

This project investigates the impact of transaction costs on portfolio built using signals from various machine learning models. The purpose of this analysis was to test which models give in to these transaction costs the most, and which models are more robust, and why. I test custom targets to see how that changes model allocation, and determine which models allow us to shield the most of our capital. 

This project was built for the Cracow Data Science Conference 2026, organized by AGH Student Research Group Econometrics, and earned 1st place in te student paper competition.

The models tested are:
- LightGBM MSE (raw returns target)
- LightGBM LambdaRank (raw returns target)
- LightGBM LambdaRank (net returns target)
- LightGBM Lambdarank (volatility-adjusted target)

The spread is estimated using the Corwin-Schulz estimator.


## Project Structure

- `src/`: Modular Python scripts for the production-ready pipeline.
- `notebooks/`: Full analysis (01), experimental research, visualizations, and strategy testing.
- `data/`: Local storage for raw, processed, and market data (git-ignored).

## Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/mean-reversion-market-physics.git
   cd mean-reversion-market-physics
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Critical Data Requirement:**
   The pipeline begins with a universe definition based on the iShares Russell 3000 ETF holdings.
   - Download the holdings CSV from the [iShares Russell 3000 ETF (IWV) product page](https://www.ishares.com/us/products/239714/ishares-russell-3000-etf).
   - Place the file at `data/raw/ishares_russell3000.csv`.
   - **Note:** The script expects the standard iShares export format (it skips the first 9 rows of metadata) and requires the columns: `Asset Class`, `Ticker`, and `Market Value`.

## Execution Order

To reproduce the analysis, run the scripts in the following sequence:

1. **Universe Selection:**
   ```bash
   python src/01_universe_sampler.py
   ```
   Filters for equities, cleans data, and performs stratified sampling by market cap to create `data/processed/trading_universe.csv`.

2. **Data Acquisition:**
   ```bash
   python src/02_data_download.py
   ```
   Fetches historical OHLCV data from Yahoo Finance.
   - **⚠️ Warning:** This step includes an intentional delay (1.5–3.5s) between requests to comply with rate limits. 
   - Downloading a full universe (e.g., 250 tickers) will take approximately **10-15 minutes**.

3. **Feature Engineering:**
   ```bash
   python src/feature_engineering_03.py
   ```
   Processes raw data into a combined panel dataset with technical indicators (Z-scores, rolling windows) stored as `engineered_panel.parquet`.

4. **Modeling & Analysis:**
   Explore the modeling logic in `src/models.py` or run the research notebooks listed below.

## Research Notebooks

The `notebooks/` directory contains the core analysis and experiments:
- **`01_full_analysis.ipynb`**: The comprehensive end-to-end analysis includeing: MSE Model, LambdaRank, LambdaRank with Sharpe-like Target, and Buy-and-Hold.
- **`02_test_engineering_exploration.ipynb`**: Exploring features and liquidity.
- **`03_test_modeling.ipynb`**: Testing first models.
- **`04_test_transaction_costs.ipynb`**: Initial implementation of the Corwin-Schulz estimator.
- **`05_test_net_return_target.ipynb`**: Experiments using raw net returns as the target.
- **`06_test_sharpe_smoothed_target.ipynb`**: Modified target modeling using volatility-adjusted returns and signal smoothing.
