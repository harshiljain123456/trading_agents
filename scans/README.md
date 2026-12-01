# Chartink-style scans

Each `.txt` file here is one scan. The daily run checks every stock in the universe
against it at the latest close and lists the matches on the website ("Scans" section).

## Add a scan from Chartink

1. Open any screener on chartink.com and copy its **scan clause** (the formula text).
2. Create a new file here, e.g. `my_breakout.txt`:

```
# name: My breakout
# source: https://chartink.com/screener/<the-screener-link>
# note: one line on what it looks for
( {cash} ( latest close > 1 day ago max( 20 , latest high ) and latest volume > latest sma( latest volume , 20 ) * 1.5 ) )
```

3. Push. The next daily run picks it up. If something in the text is not supported, the
   website shows the scan with a plain error message instead of guessing.

Only **daily candles and price/volume** are supported (no intraday candles, weekly or
monthly candles, or fundamentals like market cap / PE). `{cash}` and other segment tags
are ignored - the universe is our own list (Nifty 500).
