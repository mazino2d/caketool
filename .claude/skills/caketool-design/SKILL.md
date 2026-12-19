---
name: caketool-design
description: Design guide for growing caketool itself. Use before proposing, designing or reviewing a new caketool feature, module, config field, CLI command or plugin, and when asked what caketool should build next or whether a change fits its direction. Every change is judged against three principles - Reliability (data, code, model), Reproducibility (experiments that can be re-run and compared), Automation (auto train, auto monitor, auto alert). Not for using caketool in another project, and not for routine bug fixes (AGENTS.md covers those).
---

# Designing caketool

caketool grows feature by feature toward one goal: **a model you can trust, re-create and
leave running on its own.** Three principles say what "trust", "re-create" and "on its
own" mean. Every new feature must serve at least one of them and must not weaken any.

Read `AGENTS.md` first: its design principles (light core, protocol first, local first,
ML correctness, frozen public API) and conventions still apply. This skill adds the
direction: what to build, and how to judge a design before writing code.

## The three principles

### 1. Reliability: data, code and model you can trust

A wrong result that looks right is worse than a crash. caketool checks every input,
artifact and decision, and fails loudly with a `CaketoolError` subclass.

| Layer | caketool must guarantee | Where it lives today |
|---|---|---|
| Data | Quality checks (empty, target, missing, constant, duplicates, infinite, leakage) before training; split checks; schema recorded at training and enforced at prediction | `data/checks.py`, `data/schema.py`, `serving/predictor.py` |
| Code | Typed, tested, deterministic library code; the public API changes only additively; every bug fix comes with a failing test | `tests/`, CI `ci / gate`, `ci-compat`, `package-smoke` |
| Model | Evaluation on held-out data with the right metric for the task; no leakage; a promotion gate (minimum score, must beat the current model) before any alias moves | `modeling/evaluator.py`, `registry/` gates |

Design rules:
- **Validate at every boundary.** Data entering training, a bundle entering serving,
  rows entering `predict`, a config entering any pipeline: each is checked against what
  was recorded, not against assumptions.
- **No silent fallback.** If an input is wrong, raise or report it with a severity
  (`info` / `warn` / `error`). Never quietly fill, drop or coerce without recording it.
- **Gates, not hopes.** Anything that changes what runs in production (promote, replace a
  reference, retrain) goes through an explicit, configurable gate with a recorded reason.
- **Reports are readable.** Group findings, cap long lists, and put a one-line headline
  first. A noisy report gets ignored, and then it stops protecting anyone.

### 2. Reproducibility: every result can be re-created and compared

Experiments are worth only as much as the ability to say *why* run A beat run B, and to
get run A back.

caketool must guarantee:
- A run records everything that decides its result: the resolved config and its hash,
  the seed, the environment (Python and package versions), the git commit and dirty
  state, and fingerprints of the data and of each split.
- `caketool reproduce <run_id>` retrains from that record and the metrics match exactly.
  Anything that makes them differ is a bug.
- Runs are comparable: the same metric names for the same task, stored in the tracker,
  queryable (`runs list -m test.auc`), so choosing the best experiment is a query, not a
  spreadsheet.
- A registered model points back to the run that made it (lineage: model version → run →
  config + data fingerprints + commit).

Design rules:
- **Config is the experiment.** A new behaviour that changes results gets a config field,
  with a default that keeps old configs producing the same result. Nothing that changes
  results comes only from code, environment variables or global state.
- **Every random source takes the run seed.** That includes samplers, splitters, tuners
  and model params.
- **Record before you use.** If a feature reads a new input (a file, a reference, an
  external service), record its fingerprint or version in the run.
- **Determinism is tested.** A feature that touches training adds a test that two runs
  with the same config give identical metrics, and that changing the data changes the
  fingerprint.

### 3. Automation: auto train, auto monitor, auto alert

The lifecycle runs without a person in the loop. A person steps in only when the system
says so.

caketool must provide:
- **Auto train:** `run_training_pipeline` (and `caketool train`) runs checks → split →
  tune → train → evaluate → register → promote behind the gate with no extra code, so a
  scheduler can call it.
- **Auto monitor:** `run_monitoring` / `caketool drift` compares new data and the
  prediction log against the model's reference profile. `performance` joins delayed
  ground truth and tracks metrics over time.
- **Auto alert:** every automated step ends in a machine-readable verdict a scheduler or
  CI can act on. Today this is uneven: `DriftReport.status` + `caketool drift --fail-on`,
  `ReproduceResult.identical` + exit 1 from `reproduce`, `PromotionResult.promoted` from
  training. New steps should follow the target rule below, and old ones converge on it.

Design rules:
- **Pipelines are plain functions, not an orchestrator.** They are called from cron,
  Airflow, GitHub Actions or a notebook. caketool does not schedule; it makes every step
  safe to schedule: idempotent where possible, side effects recorded, and a clear
  success, warn or fail status.
- **Every automated step returns a verdict.** It returns a result object with `status`
  and reasons, it is tracked as a run, and its CLI exit code is non-zero when the verdict
  should stop the pipeline.
- **Thresholds live in config.** Drift thresholds, promotion gates and alert levels are
  config, versioned with the experiment, not hard-coded.
- **Alerts go through a plugin.** Sending an alert (webhook, Slack, Teams, email) is a
  `notifier` extension point behind an optional extra, never a hard dependency.

## When the principles conflict

Priority order: **Reliability > Reproducibility > Automation.** Automation multiplies
whatever it runs, so it must never weaken the other two.
- Auto retrain on new data is fine only if that data is fingerprinted (reproducible) and
  the result passes the same gate (reliable).
- Auto promote is opt-in in config. The default stops at "candidate passed the gate"
  and a person or an explicit policy moves the alias.
- If a step cannot be made both safe and unattended, ship it as a verdict (recommend,
  don't act) first.

Know the limit of reproducibility: a fingerprint proves the data *changed*; it cannot
bring old data back. `reproduce` needs the original data at the recorded path. Data
storage and versioning stay the user's job (or a future plugin), and the docs say so.

## Roadmap toward the principles

Gaps as of v2.0 (b3). Check the code before relying on this list: it ages.

| Principle | Gap | Direction |
|---|---|---|
| Automation | No alert delivery; only exit codes and result objects | A `notifier` plugin kind (`webhook` in core with stdlib only; Slack/Teams as extras) and an `alerts:` config section mapping verdicts to notifiers |
| Automation | No retrain policy: drift or a performance drop does not trigger anything | A `retrain:` policy in config (on drift status, metric drop or schedule age), evaluated by `run_monitoring`; the verdict says "retrain recommended" and a scheduler acts on it |
| Automation | Verdicts are not uniform (`status`, `identical`, `promoted`) | A common `status` (`ok` / `warn` / `fail`) + `reasons` on every pipeline result, added alongside the existing fields (additive) |
| Automation | No single "cycle" entry point | `run_cycle(cfg)`: monitor → decide → retrain → gate → promote, returning one verdict; a `caketool cycle` command |
| Reliability | The model is checked only on aggregate metrics | Slice/segment metrics and calibration checks in the evaluator, usable in the gate |
| Reliability | Reference profiles are fixed at training time | Versioned reference profiles that can be refreshed behind a gate |
| Reproducibility | Reproduce compares metrics only | Also compare predictions on the test split (hash) and report which recorded input changed (data, env, commit) |
| Reproducibility | Experiments are compared one metric at a time | `caketool runs compare <a> <b>`: diff of config, data fingerprints, env and metrics |

## How to design a feature

1. **Name the principle.** Write one sentence: "This makes caketool more
   reliable / reproducible / automated because …". If you cannot, the feature probably
   does not belong in caketool. Suggest that it stay in user code or become a plugin.
2. **Check the other two.** Go through the review checklist below. A feature that adds
   automation but makes runs non-reproducible (for example, retraining on "latest data"
   without fingerprinting it) is rejected or redesigned.
3. **Find the extension point.** Prefer a new plugin on an existing kind (check, splitter,
   adapter, tracker, registry, drift metric, tuner) over a new module. A new kind needs a
   Protocol plus local and fake implementations.
4. **Shape the config.** List the new fields, their defaults, and show that every existing
   config resolves to the same behaviour and the same config hash, or explain why it
   should not.
5. **Define the verdict.** For anything that runs unattended: what result object it
   returns, what `status` values it has, what gets tracked, and what exit code the CLI
   gives.
6. **Plan the tests.** Cover the edge cases (NaN, constant, empty, unseen categories,
   pandas 2/3), a determinism test, and a gate or verdict test for both the passing and
   the failing path.
7. **Write it down before coding.** For a non-trivial feature, put the design (steps 1–6)
   in the PR description or a GitHub issue, then implement.

## Review checklist

Use this for every feature PR. Each line needs a "yes" or a stated reason.

**Reliability**
- [ ] Inputs are validated at the boundary, and bad input fails with a `CaketoolError`
      subclass or a reported finding, never a silently wrong number.
- [ ] Nothing that changes production (alias, reference, deployed bundle) moves without a
      gate.
- [ ] Edge cases are tested (NaN, inf, constant, empty, bool and categorical, pandas 2
      and 3).
- [ ] Reports and logs stay readable on wide data (grouped, capped, headline first).

**Reproducibility**
- [ ] Every new input that affects results is in the config or fingerprinted in the run.
- [ ] Every random source uses the run seed.
- [ ] Existing configs keep their behaviour; defaults are backward compatible.
- [ ] `reproduce` still gives identical metrics, and a test proves it.

**Automation**
- [ ] The feature works from both the CLI and a pipeline function with no interactive
      step.
- [ ] Unattended steps return a result with a `status`, are tracked as runs, and map to an
      exit code.
- [ ] Thresholds and policies are config, not constants.
- [ ] Any new external service sits behind a plugin and an optional extra.

## Anti-patterns

- Adding a scheduler, a server or a database that must be running. Stay local-first; let
  users bring their own orchestrator.
- A "smart" default that changes results for existing configs.
- Catching an exception and logging it at DEBUG level. If it matters, it is a finding
  with a severity.
- A metric computed differently in training, evaluation and monitoring. There is one
  implementation in `modeling/metrics.py`.
- An alert without context. An alert names the model ref, the run id, the verdict, the
  top reasons and the threshold that was crossed.
