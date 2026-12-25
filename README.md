# Code for *Japanese Candlestick Patterns, Backtested*

40 Classic Patterns and Sakata's Five Methods, Tested on 2,898 Japanese Stocks, the Nikkei 225, and the S&P 500

All the code from *Japanese Candlestick Patterns, Backtested* by Penjamin Graham (Time & Compound Lab).

## Get the code

- Click the green **Code** button, then **Download ZIP**.
- Or with git: `git clone https://github.com/time-compound-lab/candlestick-backtest-en.git`

## Run it

Requirements: Python 3.11 or later, numpy, pandas. TA-Lib only for the *_talib*.py files and talib_compare.py

Example:

```
python my_stock.py --demo
python my_stock.py prices.csv
```

## Layout

Give `my_stock.py` a CSV of daily prices and it prints a table made with the same yardstick as the book (Chapter 12). `candles.py` holds the rules for the 40 patterns, `measure.py` the method, `verdict.py` the verdicts. `results/` has the calculated results behind the book's tables. Price data is not included (see `data/README.md`).

## License

MIT. Copy it, change it, use it.
