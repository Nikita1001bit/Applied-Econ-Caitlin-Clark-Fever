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

from sportsdataverse.wnba import espn_wnba_player_gamelog
raw = espn_wnba_player_gamelog(4433403, season=2024, return_parsed=False)
print('labels', raw['labels'][:10])
print('names', raw['names'][:10])
print('displayNames', raw['displayNames'][:10])
print('events len', len(raw['events']))
for evt in raw['events'][:1]:
    print('event keys', list(evt.keys()))
    print(evt)
