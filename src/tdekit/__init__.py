from .tde import generate_direction_table, generate_uniform_direction_table, save_direction_table_to_csv, read_direction_table_from_csv
from .tde import TDESearch
from .directions import cartesian_direction, direction_orbits
from .states import thermal_fingerprint
from ._job import inspect_job
from ._runtime import mace_potential, standalone_mace
from .feedback import export_feedback
from ._results import assess_credibility
from importlib import import_module

__version__ = "1.1.0.dev1"
__author__ = "Changrui Wang <wangchr1617@gmail.com>, Yidong Li <liyidong2023@buaa.edu.cn>"
__license__ = "MIT"

__all__ = [
    "mace_potential", "standalone_mace", "export_feedback", "assess_credibility",
    "inspect_job", "cartesian_direction", "direction_orbits", "thermal_fingerprint",
    "TDESearch", "generate_direction_table", "generate_uniform_direction_table",
    "save_direction_table_to_csv", "read_direction_table_from_csv", "ForceAnalyzer",
    "FarthestPointSample", "DescriptorAnalyzer",
]

_OPTIONAL_EXPORTS = {
    "ForceAnalyzer": "active",
    "FarthestPointSample": "fps",
    "DescriptorAnalyzer": "fps",
}


def __getattr__(name):
    module = _OPTIONAL_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value
