"""Historical paths in RF result manifests, with the shared saved result type."""

import os
from pathlib import Path

from RF.rflocate.results import RFResult, _rf_result_for_map


def _rf_source_path(source_path: str | os.PathLike[str]) -> str:
    source = os.fspath(source_path)
    if source.startswith("<") and source.endswith(">"):
        return source
    return str(Path(source).resolve())
