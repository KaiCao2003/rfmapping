"""Read the historical regular-trial dictionary using the shared spike counter."""

from RF.rflocate.trials import load_regular_rf_trials as _load_trials

__all__ = ["load_regular_rf_trials"]


def load_regular_rf_trials(session, probe, rf_maps, *, on=True, off=False, validate_pooled=True):
    trials = _load_trials(session, probe, rf_maps, on=on, off=off, validate_pooled=validate_pooled)
    # This dictionary predates the explicit spike_count unit label.
    del trials["response_units"]
    return trials
