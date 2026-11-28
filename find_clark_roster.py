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

import sportsdataverse.wnba as wnba
sched = wnba.espn_wnba_scoreboard(dates=2024, season_type=2)
fever = sched.filter((sched['home_name'].str.contains('Fever')) | (sched['away_name'].str.contains('Fever')))
for gid in fever['game_id'].head(3):
    r = wnba.espn_wnba_game_rosters(int(gid))
    print('game', gid)
    print(r.filter((r['first_name'] == 'Caitlin') | (r['full_name'].str.contains('Caitlin'))).select(['full_name','athlete_id','team_abbreviation','starter','did_not_play','valid','reason']).head(20))
