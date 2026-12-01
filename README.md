# Kronos

Built for Hack Club's [Haggle Hour Detective](https://haggle.hackclub.com/competitions/hour-detective/) challenge. Kronos predicts `hours_spent`, the hours reviewers approved for a project, from the competition's CSV features. That target is an approval outcome, not a measurement of actual work time or proof that someone overclaimed.

## Run it

The competition used Python 3.13. Put its 4,500-project `train.csv` and the supplied `test.csv` next to [predict.py](predict.py); the data is not included here. Create and activate a virtual environment, then run:

```sh
python -m pip install -r requirements.txt
python predict.py --cv
python predict.py
```

With `--cv`, the script runs five-fold cross-validation on `train.csv` and prints RMSLE (lower is better). Without it, the script trains on the full training set and writes `predictions.csv` with `project_id` and `hours_spent`.

## Model and results

Kronos fits `log1p(hours_spent)` and averages five LightGBM runs. It adds features such as active days times median lines per commit, commit timing counts, and lines added per active day. It reads the supplied features rather than fetching GitHub repos or live sites itself.

The prediction command saves LightGBM output first. When CatBoost is available, a short timed fit estimates how many iterations fit the remaining time. If that model succeeds, the script replaces the output with a 60/40 blend on the log scale. Otherwise the LightGBM output remains usable. The time budget is an estimate, not a hard training timeout.

Recorded training-set cross-validation:

| Model | RMSLE |
| --- | ---: |
| Constant median baseline | 0.9663 |
| Original histogram gradient boosting | 0.6716 ± 0.0108 |
| LightGBM with additional effort features | 0.6586 ± 0.0119 |
| LightGBM and CatBoost blend | 0.6560 ± 0.0100 |

These are five-fold training CV results, not public or final competition scores. The [competition rules](https://haggle.hackclub.com/competitions/hour-detective/rules/) score a separate hidden set: 30% for the public board and 70% for the final board.
