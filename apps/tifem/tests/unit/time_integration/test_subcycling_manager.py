"""SubcyclingManager: field registration, per-field dt and step scheduling."""

import pytest

from tifem.Time_integration import FieldConfig, SubcyclingManager


def _manager(**fields):
    manager = SubcyclingManager(dt_base=1e-6)
    for name, frequency in fields.items():
        manager.register_field(name, frequency=frequency)
    return manager


def test_register_field_stores_config():
    manager = SubcyclingManager(dt_base=1e-6)
    manager.register_field("displacement", frequency=1)
    manager.register_field("temperature", frequency=10, accumulate_rhs=True)

    disp = manager.fields["displacement"]
    assert isinstance(disp, FieldConfig)
    assert (disp.name, disp.frequency, disp.accumulate_rhs) == ("displacement", 1, False)
    assert manager.fields["temperature"].accumulate_rhs is True
    assert len(manager.fields) == 2


@pytest.mark.parametrize("frequency", [0, -1])
def test_frequency_below_one_raises(frequency):
    with pytest.raises(ValueError, match="frequency"):
        SubcyclingManager(dt_base=1e-6).register_field("displacement", frequency=frequency)


@pytest.mark.parametrize("dt_base", [0.0, -1e-6])
def test_non_positive_dt_base_raises(dt_base):
    with pytest.raises(ValueError, match="dt_base"):
        SubcyclingManager(dt_base=dt_base)


def test_duplicate_field_raises_regardless_of_options():
    manager = _manager(phase_field=100)
    with pytest.raises(ValueError, match="already registered"):
        manager.register_field("phase_field", frequency=10, accumulate_rhs=True)


def test_get_dt_is_dt_base_times_frequency():
    manager = _manager(displacement=1, temperature=10, phase_field=100)
    assert manager.get_dt("displacement") == pytest.approx(1e-6)
    assert manager.get_dt("temperature") == pytest.approx(1e-5)
    assert manager.get_dt("phase_field") == pytest.approx(1e-4)
    with pytest.raises(KeyError):
        manager.get_dt("unknown_field")


@pytest.mark.parametrize("frequency", [1, 2, 5, 100])
def test_should_solve_on_multiples_of_frequency(frequency):
    manager = _manager(field=frequency)
    for step in range(201):
        assert manager.should_solve("field", step) is (step % frequency == 0)


@pytest.mark.parametrize(
    ("step", "active"),
    [
        (0, {"a", "b", "c"}),
        (3, {"a"}),
        (5, {"b"}),
        (7, set()),
        (15, {"a", "b", "c"}),
    ],
)
def test_active_fields_for_mixed_frequencies(step, active):
    manager = _manager(a=3, b=5, c=15)
    assert set(manager.get_active_fields(step)) == active


def test_empty_manager_has_no_active_fields():
    assert len(SubcyclingManager(dt_base=1e-6).get_active_fields(0)) == 0


def test_internal_counter_drives_scheduling():
    manager = _manager(displacement=1, temperature=5)
    assert manager.step_counter == 0
    assert len(manager.get_active_fields()) == 2
    for step in range(1, 5):
        manager.advance()
        assert manager.step_counter == step
        assert manager.should_solve("temperature") is False
        assert set(manager.get_active_fields()) == {"displacement"}
    manager.advance()
    assert manager.should_solve("temperature") is True


def test_reset_restarts_schedule_and_keeps_fields():
    manager = _manager(displacement=1, temperature=5)
    for _ in range(12):
        manager.advance()

    manager.reset()

    assert manager.step_counter == 0
    assert manager.should_solve("temperature") is True
    assert manager.fields["temperature"].frequency == 5
    manager.advance()
    assert manager.should_solve("temperature") is False
