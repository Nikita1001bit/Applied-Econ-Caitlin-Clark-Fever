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

from sportsdataverse.wnba import espn_wnba_scoreboard, espn_wnba_game_rosters

sched = espn_wnba_scoreboard(dates=2024, season_type=2)
clark_games = sched.filter(sched['home_name'].str.contains('Fever') | sched['away_name'].str.contains('Fever'))
print('fever games', clark_games.shape)
print(clark_games[['game_id','date','home_name','away_name']].head())

for gid in clark_games['game_id'].head(2):
    rosters = espn_wnba_game_rosters(int(gid))
    candidates = rosters.filter((rosters['display_name'].str.contains('Clark')) | (rosters['full_name'].str.contains('Clark')))
    print('game', gid, 'rows', rosters.shape)
    print(candidates[['display_name','player_id','team_abbreviation','starter','did_not_play','statistics_href']].head())
