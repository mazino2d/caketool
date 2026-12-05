"""Pipelines: the lifecycle as plain Python functions, callable from any scheduler.

`run_training_pipeline` (train → register → promote), `reproduce_run`,
`evaluate_model`, `run_batch_inference` and `run_monitoring`.
"""

from .lifecycle import (
    ReproduceResult,
    TrainingPipelineResult,
    evaluate_model,
    load_config_text,
    promote_version,
    reproduce_run,
    run_batch_inference,
    run_monitoring,
    run_training_pipeline,
)

__all__ = [
    "ReproduceResult",
    "TrainingPipelineResult",
    "evaluate_model",
    "load_config_text",
    "promote_version",
    "reproduce_run",
    "run_batch_inference",
    "run_monitoring",
    "run_training_pipeline",
]
