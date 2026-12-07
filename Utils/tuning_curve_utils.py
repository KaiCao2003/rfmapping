"""Compatibility imports for the shared HD tuning implementation."""

from HD.tuning_curve_utils import (
    HD_CLASSIFICATION_BIN_COUNT, HD_KAPPA_CUTOFF, HD_RAW_BIN_COUNT, RAYLEIGH_ALPHA, SHUFFLE_ALPHA,
    classify_hd, save_hd_unit_lists, tuning_curve, von_mises_kappa,
)
from Utils.camera_timing import get_exposure_timestamps, make_head_direction_tsd
from Utils.statistic_utils import mean_resultant_length, rayleigh_test

generate_tuning = tuning_curve


def update_hd_classification(tuning_curves, kappa_cutoff=HD_KAPPA_CUTOFF):
    """Update class and kappa while retaining the significance flags supplied by the caller."""
    return classify_hd(tuning_curves, kappa_cutoff, refresh_significance=False)
