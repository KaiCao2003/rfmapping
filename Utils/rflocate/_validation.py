"""Compatibility import for RF.rflocate._validation."""

import sys

from RF.rflocate import _validation as implementation

sys.modules[__name__] = implementation
