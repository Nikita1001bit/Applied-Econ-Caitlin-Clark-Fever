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
        self = _Result(out)
        return self
    scipy.optimize.isotonic_regression = isotonic_regression

from sportsdataverse.wnba import load_wnba_schedule, load_wnba_player_boxscore

sched = load_wnba_schedule([2024]).to_pandas()
box = load_wnba_player_boxscore([2024]).to_pandas()

print('SCHEDULE COLUMNS')
print(list(sched.columns[:30]))
print('SAMPLE SCHEDULE ROW')
print(sched[['game_id','game_date','home_team_name','away_team_name','home_team_score','away_team_score']].head(3).to_string(index=False))
print('BOX COLUMNS')
print(list(box.columns[:30]))
for name in ['athlete_display_name','team_name','team_location','minutes','points','assists','rebounds','did_not_play','starter','field_goals_made','three_point_field_goals_made']:
    print(name, name in box.columns)
print('CLARK/BOSTON SAMPLE')
subset = box[box['athlete_display_name'].isin(['Caitlin Clark','Aliyah Boston'])][['athlete_display_name','game_id','game_date','team_name','team_location','minutes','points','assists','rebounds','did_not_play']]
print(subset.head(20).to_string(index=False))
