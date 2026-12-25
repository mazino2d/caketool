# Feature store demo: Hacker News churn

`run.py` walks through the feature store on real data, using the feature groups that
[data-platform](https://github.com/mazino2d/data-platform) defines (`features/hacker_news/`) and builds
daily with dbt:

1. **Find**: list the groups in data-platform's dbt project (`hn.activity`, `hn.engagement`).
2. **Evaluate**: does a new feature (posts in the last 1 and 3 days) help on top of them?
   `evaluate_features` trains with and without it on the same 5 folds.
3. **Train**: churn on `hn_churn_labels` (users active in the 90 days before a Monday, label =
   posts in the next 14 days); the groups are computed from raw, as of each Monday.
4. **Export**: publish the new feature as group `hn.recency` and write its dbt models (`dbt/`),
   which would go to data-platform in a pull request.
5. **Batch scoring**: score users from the latest dbt snapshots and from raw, and check both
   give the same scores (train = serve).

```bash
pip install "caketool[bigquery,lightgbm]"
gcloud auth application-default login
# data-platform's manifest for the target to read
(cd ../data-platform/dbt && GCP_PROJECT_ID=dataplatform-as-se1-dev dbt parse --target prod)
python run.py --manifest ../data-platform/dbt/target/manifest.json \
    --project dataplatform-as-se1-dev --scratch-dataset hacker_news_features
```

On dev data (December 2026, 1 user in 50, 14 Mondays): baseline AUC 0.853 over 5 folds; the
recency feature adds +0.0008 ± 0.0007 (better in 4 of 5 folds); test AUC 0.824; scores from
the snapshots equal scores from raw on 2,000 users.

With `--feast-registry gs://dataplatform-as-se1-dev-feast-registry/registry.db` (and
`caketool[feast]`, Python 3.11+), the groups come from the Feast registry that data-platform
publishes to instead of the dbt manifest, and a sixth step reads the snapshot through Feast's
`get_historical_features`. On dev data, steps 1 to 5 give the same results as with the dbt
catalog, and Feast returns exactly the values of the dbt table.

With `--vertex vertex://dataplatform-as-se1-dev/asia-southeast1/dataplatform-as-se1-dev-ml-runs`
(and `caketool[vertex]`), the runs go to Vertex AI Experiments (experiment `hn-churn`) and
their artifacts to that bucket; the model registry stays local. On dev data the results are
the same as with the local tracker, and the model registered from the Vertex run scores the
same as one registered from a local run.

The same from the shell:

```bash
caketool features list --backend dbt --catalog manifest.json
caketool features evaluate experiment.yaml --new recent_items_count_w3d --folds 5
caketool features export hn.recency --layers 2 --reload 45d --out dbt/
caketool predict hn-churn@prod -i users.parquet -o scores.parquet --snapshots manifest.json
```
