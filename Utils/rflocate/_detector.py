"""Compatibility import for RF.rflocate._detector."""

import sys

from RF.rflocate import _detector as implementation

sys.modules[__name__] = implementation
