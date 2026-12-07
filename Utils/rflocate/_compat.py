"""Bind the historical mask and manifest rules to the shared RF array views."""

from RF.rflocate._compat import _RFDetectionCompatibility as NativeRFViews
from . import detection


class _RFDetectionCompatibility(NativeRFViews):
    __slots__ = ()
    _detection = detection
