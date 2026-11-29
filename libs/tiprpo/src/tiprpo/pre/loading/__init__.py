"""Time-varying load values shared by the apps' loading and boundary-condition configs."""

from tiprpo.pre.loading.time_varying import TIME_VARYING_KINDS, evaluate_time_varying

__all__ = ["TIME_VARYING_KINDS", "evaluate_time_varying"]
