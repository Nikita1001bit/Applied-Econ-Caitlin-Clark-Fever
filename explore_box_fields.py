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

from sportsdataverse.wnba import load_wnba_player_boxscore
box = load_wnba_player_boxscore([2024]).to_pandas()
print(list(box.columns))
print(box[['athlete_display_name','game_id','minutes','points','assists','rebounds']].head(10).to_string(index=False))
print('Clark rows count', (box['athlete_display_name']=='Caitlin Clark').sum())
print('Boston rows count', (box['athlete_display_name']=='Aliyah Boston').sum())
