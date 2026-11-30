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

A histogram gradient-boosting model fits `log1p(hours_spent)`. The script maps ordinal buckets to numbers, one-hot encodes categorical fields and adds ratios such as lines per commit and commits per active day. It reads the supplied features rather than fetching GitHub repos or live sites itself.

Recorded training-set cross-validation:

| Model | RMSLE |
| --- | ---: |
| Constant median baseline | 0.9663 |
| Kronos | 0.6716 ± 0.0108 |

These are the original five-fold CV results. The [competition rules](https://haggle.hackclub.com/competitions/hour-detective/rules/) score a separate hidden set: 30% for the public board and 70% for the final board. The next things I'd test are additional code and README features, tuning and an ensemble against the same folds.
