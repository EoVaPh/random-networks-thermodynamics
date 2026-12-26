"""Run the brute-force finite-N checks without requiring pytest."""
from pathlib import Path
import importlib.util
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

path = ROOT / "tests" / "test_network_thermodynamics.py"
spec = importlib.util.spec_from_file_location("network_thermodynamics_tests", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

checks = [getattr(module, name) for name in sorted(dir(module)) if name.startswith("test_")]
for check in checks:
    check()
    print("PASS", check.__name__)
print(f"{len(checks)} checks passed")
