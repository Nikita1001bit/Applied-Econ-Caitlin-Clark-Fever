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

import sportsdataverse
import sportsdataverse.wnba as wnba
print('module', wnba)
attrs = [a for a in dir(wnba) if not a.startswith('_')]
print('count', len(attrs))
for a in attrs:
    if 'load' in a.lower() or 'schedule' in a.lower() or 'box' in a.lower() or 'roster' in a.lower() or 'game' in a.lower() or 'player' in a.lower() or 'team' in a.lower():
        print(a)
