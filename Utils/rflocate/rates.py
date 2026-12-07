"""Compatibility import for RF.rflocate.rates."""

import sys

from RF.rflocate import rates as implementation

sys.modules[__name__] = implementation
