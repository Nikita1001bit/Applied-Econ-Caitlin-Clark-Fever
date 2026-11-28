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
for c in sched.columns:
    if 'team' in c.lower() or 'score' in c.lower() or 'opp' in c.lower() or 'home' in c.lower() or 'away' in c.lower() or 'game_' in c.lower() or 'status' in c.lower():
        print(c)
print(sched[['id','date','home_team_name','away_team_name','home_team_score','away_team_score']].head(5).to_string(index=False))
