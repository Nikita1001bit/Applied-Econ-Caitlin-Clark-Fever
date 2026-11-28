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

import inspect
import sportsdataverse.wnba as wnba
cands = ['load_wnba_schedule','load_wnba_rosters','load_wnba_game_rosters','load_wnba_player_boxscore','load_wnba_stats_schedules','load_wnba_stats_game_rosters','load_wnba_stats_player_boxscores','load_wnba_stats_player_game_logs']
for name in cands:
    obj = getattr(wnba, name)
    print('\n###', name)
    print('signature:', inspect.signature(obj))
    try:
        print(obj.__doc__.splitlines()[0])
    except Exception:
        print('no doc')
