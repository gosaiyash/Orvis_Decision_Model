"""
run_tests.py  --  Run all tests and print a summary.

Usage:
  python tests/run_tests.py
"""
import os
import sys
import importlib
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

TEST_MODULES = ["test_tokenizer", "test_vocabulary", "test_model", "test_smoke"]


def run_module(name):
    sys.path.insert(0, os.path.dirname(__file__))
    mod = importlib.import_module(name)
    tests = [(k, v) for k, v in vars(mod).items() if k.startswith("test_") and callable(v)]
    passed = 0
    failed = 0
    for tname, tfunc in tests:
        try:
            tfunc()
            print(f"  PASS  {name}.{tname}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {name}.{tname}: {e}")
            failed += 1
        except Exception as e:
            print(f"  ERROR {name}.{tname}: {e}")
            traceback.print_exc()
            failed += 1
    return passed, failed


def main():
    total_pass = 0
    total_fail = 0
    for mod_name in TEST_MODULES:
        print(f"\n--- {mod_name} ---")
        p, f = run_module(mod_name)
        total_pass += p
        total_fail += f

    print(f"\n{'='*50}")
    print(f"  Total: {total_pass} passed, {total_fail} failed")
    if total_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
