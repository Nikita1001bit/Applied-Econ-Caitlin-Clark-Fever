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
        r = _Result(out)
        return r
    scipy.optimize.isotonic_regression = isotonic_regression

from sportsdataverse.wnba import load_wnba_schedule
sched = load_wnba_schedule([2024]).to_pandas()
print(sched.columns.tolist())
print('TEAM/SCORE RELATED FIELDS:')
for c in sched.columns:
    lc = c.lower()
    if any(k in lc for k in ['team', 'score', 'home', 'away', 'opp', 'game_']) and 'logo' not in lc and 'color' not in lc and 'player' not in lc:
        print(c)
