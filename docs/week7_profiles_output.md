# Default profiles backtested on synthetic data (day 35)

Synthetic random-walk bars and synthetic context series: the table shows that every profile runs end to end with its bar size, session and cost model. It says nothing about real markets. Long/flat only (the short side is Week 8).

| profile | symbol | bars | strategy | slice | trades | CAGR | Sharpe | max DD | buy&hold CAGR | note |
|---|---|---|---|---|---|---|---|---|---|---|
| swing_equity | SPY | 1d | sma_cross@20_50 | oos | 18 | -0.009 | -0.53 | -0.049 | -0.078 |  |
| swing_equity | SPY | 1d | macd_cross@12_26_9 | oos | 53 | -0.002 | -0.07 | -0.071 | -0.078 |  |
| swing_equity | SPY | 1d | donchian@20 | oos | 20 | -0.007 | -0.36 | -0.062 | -0.078 |  |
| swing_equity | SPY | 1d | supertrend@10_3 | oos | 20 | -0.002 | -0.11 | -0.061 | -0.078 |  |
| swing_equity | SPY | 1d | rsi_extreme@14_30_70 | oos | 0 | 0.000 | 0.00 | 0.000 | -0.078 |  |
| swing_equity | SPY | 1d | bollinger_bounce@20_2 | oos | 16 | -0.004 | -0.22 | -0.057 | -0.078 |  |
| swing_equity | SPY | 1d | zscore_revert@20 | oos | 27 | 0.001 | 0.06 | -0.032 | -0.078 |  |
| swing_equity | SPY | 1d | roc@20 | oos | 55 | -0.006 | -0.25 | -0.054 | -0.078 |  |
| swing_equity | SPY | 1d | atr_breakout@14_2 | oos | 1 | -0.001 | -0.41 | -0.009 | -0.078 |  |
| swing_equity | SPY | 1d | keltner_squeeze@20 | oos | 7 | 0.006 | 0.53 | -0.013 | -0.078 |  |
| swing_equity | SPY | 1d | lgbm_direction@h1 | oos | 178 | -0.011 | -0.39 | -0.077 | -0.078 |  |
| swing_equity | SPY | 1d | vcp_pocket_pivot | oos | 12 | -0.009 | -0.65 | -0.044 | -0.078 |  |
| swing_equity | SPY | 1d | pead@20 | oos | 0 | 0.000 | 0.00 | 0.000 | -0.078 |  |
| position_etf | SPY | 1d | sma_cross@20_50 | oos | 12 | 0.016 | 1.04 | -0.016 | 0.155 |  |
| position_etf | SPY | 1d | tsmom_12_1 | oos | 3 | -0.003 | -0.09 | -0.102 | 0.155 |  |
| position_etf | SPY | 1d | ewmac@carver | oos | 4 | -0.004 | -0.55 | -0.030 | 0.155 |  |
| position_etf | SPY | 1d | faber_10m | oos | 3 | 0.026 | 0.63 | -0.089 | 0.155 |  |
| position_etf | SPY | 1d | dual_momentum@12_0.2 | oos | 3 | -0.004 | -0.95 | -0.025 | 0.155 |  |
| position_etf | SPY | 1d | turn_of_month | oos | 60 | -0.001 | -0.04 | -0.068 | 0.155 |  |
| position_equity | AAPL | 1d | tsmom_12_1 | oos | 2 | 0.017 | 0.70 | -0.055 | -0.050 |  |
| position_equity | AAPL | 1d | high52 | oos | 3 | -0.002 | -0.31 | -0.026 | -0.050 |  |
| position_equity | AAPL | 1d | trend_template | oos | 6 | 0.000 | 0.03 | -0.008 | -0.050 |  |
| position_equity | AAPL | 1d | dual_momentum@12_0.2 | oos | 3 | 0.008 | 0.44 | -0.056 | -0.050 |  |
| position_equity | AAPL | 1d | weinstein_stage2 | oos | 0 | 0.000 | 0.00 | 0.000 | -0.050 |  |
| swing_fx | EURUSD | 4h | sma_cross@120_300 | oos | 5 | 0.005 | 0.62 | -0.007 | -0.032 |  |
| swing_fx | EURUSD | 4h | macd_cross@72_156_54 | oos | 21 | -0.013 | -0.81 | -0.038 | -0.032 |  |
| swing_fx | EURUSD | 4h | donchian@120 | oos | 15 | -0.002 | -0.18 | -0.016 | -0.032 |  |
| swing_fx | EURUSD | 4h | supertrend@60_3 | oos | 44 | -0.013 | -0.55 | -0.042 | -0.032 |  |
| swing_fx | EURUSD | 4h | ewmac@carver | oos | 11 | 0.005 | 0.43 | -0.015 | -0.032 |  |
| swing_fx | EURUSD | 4h | kama_er | oos | 139 | 0.012 | 0.50 | -0.023 | -0.032 |  |
| swing_fx | EURUSD | 4h | fx_carry_trend@96_384_0.5 | oos | 9 | -0.007 | -0.69 | -0.024 | -0.032 |  |
| swing_fx | EURUSD | 4h | cot_extreme@96_384 | oos | 5 | -0.004 | -0.52 | -0.017 | -0.032 |  |
| swing_crypto | BTC-USD | 4h | sma_cross@120_300 | oos | 10 | -0.004 | -0.26 | -0.024 | 0.016 |  |
| swing_crypto | BTC-USD | 4h | macd_cross@72_156_54 | oos | 26 | -0.008 | -0.58 | -0.027 | 0.016 |  |
| swing_crypto | BTC-USD | 4h | donchian@120 | oos | 16 | 0.007 | 0.57 | -0.017 | 0.016 |  |
| swing_crypto | BTC-USD | 4h | supertrend@60_3 | oos | 63 | -0.033 | -1.31 | -0.096 | 0.016 |  |
| swing_crypto | BTC-USD | 4h | ewmac@carver | oos | 17 | -0.005 | -0.37 | -0.029 | 0.016 |  |
| swing_crypto | BTC-USD | 4h | kama_er | oos | 197 | -0.080 | -2.80 | -0.184 | 0.016 |  |
| swing_crypto | BTC-USD | 4h | avwap_reclaim | oos | 38 | -0.024 | -1.48 | -0.062 | 0.016 |  |
| swing_crypto | BTC-USD | 4h | funding_contrarian | oos | 4 | -0.003 | -0.51 | -0.010 | 0.016 |  |
| swing_commodity | GOLD | 1d | sma_cross@20_50 | oos | 11 | 0.002 | 0.15 | -0.037 | -0.129 |  |
| swing_commodity | GOLD | 1d | macd_cross@12_26_9 | oos | 52 | -0.021 | -0.77 | -0.136 | -0.129 |  |
| swing_commodity | GOLD | 1d | donchian@20 | oos | 19 | -0.012 | -0.70 | -0.070 | -0.129 |  |
| swing_commodity | GOLD | 1d | supertrend@10_3 | oos | 12 | -0.003 | -0.23 | -0.046 | -0.129 |  |
| swing_commodity | GOLD | 1d | tsmom_12_1 | oos | 3 | 0.002 | 0.10 | -0.051 | -0.129 |  |
| swing_commodity | GOLD | 1d | ewmac@carver | oos | 3 | 0.003 | 0.35 | -0.017 | -0.129 |  |
| swing_commodity | GOLD | 1d | cot_extreme | oos | 3 | 0.003 | 0.54 | -0.010 | -0.129 |  |
| day_equity | SPY | 5m | orb@15 | full | 16 | -0.054 | -6.68 | -0.014 | 0.147 | intraday profiles run one full-history run (walk-forward blocks in days: later); |
| day_equity | SPY | 5m | vwap_revert@2sd | full | 20 | -0.041 | -7.25 | -0.010 | 0.147 | intraday profiles run one full-history run (walk-forward blocks in days: later); |
| day_equity | SPY | 5m | intraday_momentum | full | 25 | -0.073 | -11.83 | -0.019 | 0.147 | intraday profiles run one full-history run (walk-forward blocks in days: later); |
| day_fx | EURUSD | 15m | vwap_revert@2sd | full | 25 | -0.006 | -0.91 | -0.008 | -0.053 | intraday profiles run one full-history run (walk-forward blocks in days: later); |
| day_fx | EURUSD | 15m | session_breakout | full | 34 | -0.010 | -1.55 | -0.009 | -0.053 | intraday profiles run one full-history run (walk-forward blocks in days: later); |
| day_crypto | BTC-USD | 15m | vwap_revert@2sd | full | 40 | -0.088 | -8.02 | -0.044 | -0.229 | intraday profiles run one full-history run (walk-forward blocks in days: later); |
| day_crypto | BTC-USD | 15m | session_breakout | full | 53 | -0.121 | -8.82 | -0.061 | -0.229 | intraday profiles run one full-history run (walk-forward blocks in days: later); |
