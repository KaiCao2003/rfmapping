"""Historical RF views retain connected-component centers on transformed maps."""

from RF.rflocate.models import RFMap as NativeRFMap, RFMapList as NativeRFMapList
from ._compat import _RFDetectionCompatibility

__all__ = ["RFMap", "RFMapList", "asrfmap"]


class RFMap(_RFDetectionCompatibility, NativeRFMap):
    __slots__ = ()
    # Historical projection metadata is part of saved detection identities.
    _record_missing_as_zero = False


class RFMapList(_RFDetectionCompatibility, NativeRFMapList):
    __slots__ = ()
    map_type = RFMap


asrfmap = RFMap.from_array
