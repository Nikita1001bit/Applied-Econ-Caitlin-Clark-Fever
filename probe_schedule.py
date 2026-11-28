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

from sportsdataverse.wnba import espn_wnba_schedule, espn_wnba_scoreboard

for fn in [espn_wnba_schedule, espn_wnba_scoreboard]:
    print('\n---', fn.__name__)
    try:
        out = fn(dates=2024, season_type=2) if fn is espn_wnba_schedule else fn(dates=2024, season_type=2)
        print(type(out), getattr(out, 'shape', None))
        if hasattr(out, 'columns'):
            print(list(out.columns[:25]))
            print(out.head(3))
    except Exception as e:
        print('ERROR', type(e), e)
