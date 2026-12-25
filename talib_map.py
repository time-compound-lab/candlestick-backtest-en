"""This book's patterns and the matching TA-Lib functions (+1 = buy, -1 = sell)"""
MAP = {
    "Bullish engulfing": ("CDLENGULFING", 1), "Bearish engulfing": ("CDLENGULFING", -1), "Hammer": ("CDLHAMMER", 1),
    "Hanging man": ("CDLHANGINGMAN", -1), "Inverted hammer": ("CDLINVERTEDHAMMER", 1), "Shooting star": ("CDLSHOOTINGSTAR", -1),
    "Three white soldiers": ("CDL3WHITESOLDIERS", 1), "Three black crows": ("CDL3BLACKCROWS", -1), "Morning star": ("CDLMORNINGSTAR", 1),
    "Evening star": ("CDLEVENINGSTAR", -1), "Piercing line": ("CDLPIERCING", 1), "Dark cloud cover": ("CDLDARKCLOUDCOVER", -1),
    "Bullish harami": ("CDLHARAMI", 1), "Bearish harami": ("CDLHARAMI", -1), "Three inside up": ("CDL3INSIDE", 1),
    "Three inside down": ("CDL3INSIDE", -1), "Deliberation": ("CDLSTALLEDPATTERN", -1), "Advance block": ("CDLADVANCEBLOCK", -1),
    "Rising three methods": ("CDLRISEFALL3METHODS", 1), "Falling three methods": ("CDLRISEFALL3METHODS", -1),
}
