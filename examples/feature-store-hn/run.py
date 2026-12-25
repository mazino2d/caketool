"""Feature store demo on Hacker News: reuse feature groups, add a feature, evaluate it,
export it to dbt, and score in batch from the dbt snapshots.

The groups ``hn.activity`` and ``hn.engagement`` are defined in data-platform
(``features/hacker_news/``) and built daily by its DAG into ``hacker_news_features``;
``hn_churn_labels`` labels users active in the 90 days before each Monday by whether they
post in the next 14 days. Needs ``caketool[bigquery,lightgbm]``, Application Default
Credentials with BigQuery access to the project, and data-platform's dbt manifest for the
target to read (``cd dbt && dbt parse --target prod`` with ``GCP_PROJECT_ID`` set)::

    python run.py --manifest ../data-platform/dbt/target/manifest.json \\
        --project dataplatform-as-se1-dev --scratch-dataset hacker_news_features

Writes ``.caketool/`` (runs, models, a local catalog) and ``dbt/`` next to this file.

With ``--feast-registry gs://…/registry.db`` (``caketool[feast]``) the groups are read
from the Feast registry that data-platform's DAG publishes to instead of the dbt manifest,
and a last step reads the snapshot through Feast's ``get_historical_features``.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import caketool
from caketool.core import FeatureGroup
from caketool.core.config import CatalogConfig
from caketool.data.dbt import dbt_relation
from caketool.data.io import data_source
from caketool.features import DbtCatalog, LocalCatalog, export_dbt_layers, get_catalog
from caketool.features.evaluation import evaluate_features
from caketool.features.store import GroupSnapshots
from caketool.serving import Predictor

HERE = Path(__file__).parent
LOCATION = "asia-southeast1"
NEW = ["recent_items_count_w1d", "recent_items_count_w3d", "recent_share_3d_30d"]


def config(
    manifest: str,
    project: str,
    scratch: str,
    labels: str,
    sample: int,
    since: str,
    catalog: dict | None = None,
    vertex: str | None = None,
) -> caketool.ExperimentConfig:
    """Churn experiment: the two groups from the catalog plus a new recency feature."""
    return caketool.load_config(
        {
            "name": "hn-churn",
            "task": "binary",
            "seed": 42,
            "connections": {
                "dwh": {
                    "type": "bigquery",
                    "options": {"project": project, "location": LOCATION, "scratch_dataset": scratch},
                }
            },
            "data": {
                "source": {
                    "type": "bigquery",
                    "connection": "dwh",
                    # a stable sample of users, every Monday since `since`
                    "query": (
                        f"SELECT user_name, TIMESTAMP(as_of) AS as_of, active_next_14d FROM `{labels}` "
                        f"WHERE as_of >= '{since}' AND MOD(ABS(FARM_FINGERPRINT(user_name)), {sample}) = 0 "
                        "ORDER BY user_name, as_of"
                    ),
                },
                "target": "active_next_14d",
                "group_column": "user_name",
                "time_column": "as_of",
            },
            "split": {"method": "group", "test_size": 0.2},
            "model": {"type": "lightgbm", "params": {"n_estimators": 300, "learning_rate": 0.05, "verbose": -1}},
            # runs go to Vertex AI Experiments when given a vertex:// uri, else to the local store;
            # the model registry stays local either way
            "tracking": {"backend": "vertex", "uri": vertex} if vertex else {"uri": str(HERE / ".caketool")},
            "registry": {"uri": str(HERE / ".caketool")},
            "features": {
                "engine": "bigquery",
                "connection": "dwh",
                "as_of": {"column": "as_of", "granularity": "day"},
                "catalog": catalog or {"backend": "dbt", "uri": manifest, "options": {"connection": "dwh"}},
                "groups": ["hn.activity:1", "hn.engagement:1"],
                # the new feature: activity in the last 1 and 3 days, from the same staging table
                "tables": {
                    "items": {
                        "source": {
                            "type": "dbt",
                            "table": "stg_hn_items",
                            "connection": "dwh",
                            "options": {"manifest": manifest},
                        },
                        "key": "user_name",
                        "time_column": "created_at",
                    }
                },
                "aggregations": [
                    {
                        "table": "items",
                        "funcs": ["count"],
                        "windows": ["1d", "3d"],
                        "on": "user_name",
                        "prefix": "recent_items",
                    }
                ],
                "derived": [
                    {"name": "recent_share_3d_30d", "expr": "recent_items_count_w3d / hn_activity_items_count_w30d"}
                ],
            },
        }
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--project", required=True)
    p.add_argument("--scratch-dataset", required=True, help="Dataset for caketool's temporary tables.")
    p.add_argument("--sample", type=int, default=50, help="Keep 1 user in N.")
    p.add_argument("--since", default="2026-09-01", help="First Monday of the training labels.")
    p.add_argument("--feast-registry", help="Read the groups from this Feast registry instead of the manifest.")
    p.add_argument(
        "--vertex",
        metavar="URI",
        help="Log the runs to Vertex AI Experiments: vertex://<project>/<location>/<bucket> (caketool[vertex]).",
    )
    args = p.parse_args()
    manifest = str(Path(args.manifest).resolve())
    import json

    labels = dbt_relation(json.loads(Path(manifest).read_text()), "hn_churn_labels")

    # 1. Find: the groups published by data-platform, in its dbt project or its Feast registry.
    catalog = None
    if args.feast_registry:
        catalog = {
            "backend": "feast",
            "uri": args.feast_registry,
            "options": {
                "manifest": manifest,
                "connection": "dwh",
                # where Feast's own queries run and keep their temporary tables
                "offline_store": {
                    "type": "bigquery",
                    "project_id": args.project,
                    "location": LOCATION,
                    "dataset": args.scratch_dataset,
                },
            },
        }
    cat = get_catalog(CatalogConfig(**catalog)) if catalog else DbtCatalog(manifest, connection="dwh")
    for g in cat.list():
        print(f"group {g.ref:<18} entity={g.entity:<10} owner={g.owner}  {(g.description or '').strip()[:70]}")

    # 2. Evaluate: does the new recency feature help on top of the groups?
    cfg = config(manifest, args.project, args.scratch_dataset, labels, args.sample, args.since, catalog, args.vertex)
    df = data_source(cfg.data, cfg.connections).read()
    print(f"\n{len(df)} labelled rows, {df['user_name'].nunique()} users, {df['as_of'].nunique()} Mondays")
    report = evaluate_features(cfg, NEW, df=df, folds=5)
    print(report.summary())

    # 3. Train with every feature; the run records the group versions and hashes.
    result = caketool.run_training_pipeline(cfg, df, promote_to="prod")
    print(f"\nrun {result.run_id}: test AUC {result.metrics['test.auc']:.4f}, registered {result.version.ref}")

    # 4. Export: publish the new feature as a group and write its dbt models (a PR to data-platform).
    recency = FeatureGroup.model_validate(
        {
            "name": "hn.recency",
            "version": 1,
            "entity": "user_name",
            "owner": "demo",
            "description": "Items a user posted in the last 1 and 3 days.",
            "tables": {
                "items": {
                    "source": {"type": "dbt", "table": "stg_hn_items"},
                    "key": "user_name",
                    "time_column": "created_at",
                }
            },
            "aggregations": [{"table": "items", "funcs": ["count"], "windows": ["1d", "3d"], "prefix": "recent_items"}],
        }
    )
    LocalCatalog(str(HERE / ".caketool" / "features")).publish(recency)
    for model in export_dbt_layers(recency, lookback="90d", reload="45d"):
        for path in model.write(HERE / "dbt"):
            print(f"wrote {path.relative_to(HERE)}")

    # 5. Batch scoring from the dbt snapshots, against scoring from raw: train = serve.
    store = GroupSnapshots(manifest, project=args.project, location=LOCATION)
    activity = cat.get("hn.activity", 1)
    day, rows = store.read(activity)
    users = rows["user_name"].drop_duplicates().sample(min(2000, len(rows)), random_state=0)
    score = pd.DataFrame({"user_name": users.to_numpy(), "as_of": pd.Timestamp(day, tz="UTC")})
    from_snapshots = Predictor.from_registry("hn-churn@prod", HERE / ".caketool", snapshots=store, snapshot_date=day)
    from_raw = Predictor.from_registry("hn-churn@prod", HERE / ".caketool")
    a, b = from_snapshots.predict_score(score), from_raw.predict_score(score)
    print(f"\nscored {len(score)} users at {day}: max |snapshot - raw| = {np.max(np.abs(a - b)):.2e}")
    for ref, info in from_snapshots.last_snapshots.groups.items():
        print(f"  {ref}: {info['relation']} ({info['not_in_snapshot']} users not in the snapshot)")
    if not np.allclose(a, b, rtol=1e-9, atol=1e-12):
        raise SystemExit("scores from the snapshots differ from scores computed from raw")

    # 6. Feast: the same snapshot through Feast's point-in-time retrieval.
    if args.feast_registry:
        refs = cat.feature_refs(activity)
        entities = score.rename(columns={"as_of": "event_timestamp"})
        entities["event_timestamp"] += pd.Timedelta("12h")  # any time of the snapshot's day
        feast_rows = cat.store.get_historical_features(entity_df=entities, features=refs).to_df()
        names = [r.split(":", 1)[1] for r in refs]
        # the table the feature view reads, which may be another target than the manifest's
        relation = cat.store.get_feature_view(refs[0].split(":")[0]).tags["caketool.table"]
        truth = store.client.query(f"SELECT * FROM `{relation}` WHERE snapshot_date = '{day}'").to_dataframe()
        both = truth.merge(feast_rows, on="user_name", suffixes=("", "_feast"))
        a_, b_ = both[names].astype(float).to_numpy(), both[[f"{n}_feast" for n in names]].astype(float).to_numpy()
        same = (a_ == b_) | (np.isnan(a_) & np.isnan(b_))
        print(f"\nFeast get_historical_features: {len(both)} users, {int((~same).sum())} values differ from {relation}")
        absent = feast_rows[~feast_rows["user_name"].isin(truth["user_name"])]
        if len(absent) and absent[names].notna().any().any():
            raise SystemExit("Feast returned features for users the snapshot does not have")
        if not len(both) or not same.all():
            raise SystemExit("Feast returned other values than the dbt snapshot")


if __name__ == "__main__":
    main()
