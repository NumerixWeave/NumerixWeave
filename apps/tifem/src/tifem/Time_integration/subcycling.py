"""Multi-rate subcycling: each registered field is solved every ``frequency`` base steps.

``SubcyclingManager.register_field`` / ``get_active_fields`` / ``advance``;
a field's effective step is ``dt_base * frequency``.
"""

from dataclasses import dataclass


@dataclass
class FieldConfig:
    """Subcycling settings of one field; ``last_solve_step == -1`` means never solved."""

    name: str
    frequency: int
    accumulate_rhs: bool = False
    last_solve_step: int = -1


class SubcyclingManager:
    """Track which registered fields are due at each base step."""

    def __init__(self, dt_base: float):
        """Create a manager with base step ``dt_base > 0`` (raises ``ValueError`` otherwise)."""
        if dt_base <= 0:
            raise ValueError(f"dt_base must be positive, got {dt_base}")

        self.dt_base = float(dt_base)
        self.fields: dict[str, FieldConfig] = {}
        self.step_counter = 0

    def register_field(
        self,
        name: str,
        frequency: int = 1,
        accumulate_rhs: bool = False,
    ) -> None:
        """Register a unique field solved every ``frequency >= 1`` base steps."""
        if frequency < 1:
            raise ValueError(f"frequency must be >= 1, got {frequency}")

        if name in self.fields:
            raise ValueError(f"Field '{name}' is already registered")

        self.fields[name] = FieldConfig(
            name=name,
            frequency=frequency,
            accumulate_rhs=accumulate_rhs,
            last_solve_step=-1,
        )

    def should_solve(self, field_name: str, step: int | None = None) -> bool:
        """Return whether ``field_name`` is due at ``step`` (default: current step)."""
        if step is None:
            step = self.step_counter

        field = self.fields[field_name]
        return step % field.frequency == 0

    def get_dt(self, field_name: str) -> float:
        """Return the field's effective step ``dt_base * frequency``."""
        return self.dt_base * self.fields[field_name].frequency

    def get_active_fields(self, step: int | None = None) -> list[str]:
        """Return the fields due at ``step`` (default: current step)."""
        if step is None:
            step = self.step_counter

        return [name for name in self.fields if self.should_solve(name, step)]

    def advance(self) -> None:
        """Increment step counter."""
        self.step_counter += 1

    def reset(self) -> None:
        """Reset step counter to zero."""
        self.step_counter = 0

    def update_last_solve(self, field_name: str) -> None:
        """Record the current step as the field's last solve."""
        self.fields[field_name].last_solve_step = self.step_counter

    def get_accumulated_dt(self, field_name: str) -> float:
        """Return the time since the field's last solve (since step 0 if never solved)."""
        field = self.fields[field_name]
        if field.last_solve_step < 0:
            return self.dt_base * self.step_counter
        else:
            steps_since = self.step_counter - field.last_solve_step
            return self.dt_base * steps_since
