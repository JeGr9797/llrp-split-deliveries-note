"""Quick check (about 30 s): Table 1 and the stored flexible-ILS runs.

    python -m pytest tests            # or: python tests/test_quick.py
Requires the original repository (python run_all.py --clone --skip 1,2,3,4,5,6 clones it).
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llrpcheck import check_released, flexible  # noqa: E402
from llrpcheck.external import DEFAULT_PATH, ensure_original_repo  # noqa: E402

ORIG = ensure_original_repo(ROOT / DEFAULT_PATH, clone=False)


def test_table1():
    with tempfile.TemporaryDirectory() as tmp:
        s = check_released.run(ORIG, Path(tmp))
    assert s["table1"] == {"feasible_equal": 622, "feasible_lower": 123, "infeasible_equal": 63,
                           "infeasible_lower": 332, "reported_higher": 0}
    assert s["defects"]["no_quantity_allocation"] == 387
    assert s["defects"]["too_many_routes"] == 10
    assert s["defects"]["customer_unserved"] == 2
    assert s["defects"]["zero_quantity_only"] == 2
    assert s["instances_with_infeasible"] == 22
    assert s["instances_zero_variability"] == 18


def test_flexible_runs():
    with tempfile.TemporaryDirectory() as tmp:
        s = flexible.check_results(ORIG, ROOT / "results" / "flexible_ils_runs.csv", Path(tmp))
    assert s["runs"] == 1140 and s["runs_with_errors"] == 0
    assert s["seeds"] == [2026, 2055]


if __name__ == "__main__":
    test_table1()
    test_flexible_runs()
    print("all checks passed")
