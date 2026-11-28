import numpy as np
import scipy.optimize
if not hasattr(scipy.optimize, 'isotonic_regression'):
    from sklearn.isotonic import IsotonicRegression
    def isotonic_regression(y, weights=None, increasing=True):
        x = np.arange(len(y), dtype=float)
        model = IsotonicRegression(increasing=increasing)
        if weights is None:
            model.fit(x, y)
        else:
            model.fit(x, y, sample_weight=weights)
        out = model.predict(x)
        class _Result:
            def __init__(self, x):
                self.x = x
        return _Result(out)
    scipy.optimize.isotonic_regression = isotonic_regression

import pandas as pd
from sportsdataverse.wnba import load_wnba_stats_schedules, load_wnba_stats_game_rosters, load_wnba_stats_player_boxscores

for fn in [load_wnba_stats_schedules, load_wnba_stats_game_rosters, load_wnba_stats_player_boxscores]:
    name = fn.__name__
    print('\n###', name)
    try:
        df = fn([2024, 2025])
        print(type(df), df.shape if hasattr(df, 'shape') else 'na')
        if hasattr(df, 'columns'):
            print(list(df.columns[:30]))
            print(df.head(2).to_string(index=False))
    except Exception as e:
        print('ERROR', type(e), e)
