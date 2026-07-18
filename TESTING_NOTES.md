# Notes on test execution in constrained environments

This project's test suite (`tests/`) is written against the standard
`pytest` API (`pytest.approx`, `pytest.fixture`). In environments with
normal internet access, simply run:

```bash
pip install -r requirements.txt
pytest tests/ -v
```

## Sandboxed validation

The reference implementation in this repository was developed and
validated inside a network-isolated sandbox without the ability to `pip
install` packages from PyPI (including `pytest` itself). To validate the
test suite in that environment, a ~60-line drop-in shim providing only
`pytest.approx` and `pytest.fixture` was used together with a minimal
custom test collector/runner (not included in this repository — it is a
development-time tool, not project code). All tests passed under both the
shim and are expected to pass identically under real `pytest`, since the
shim exactly replicates the semantics of the two pytest features the suite
actually uses.

If you are running in a similarly constrained environment and do not have
network access to install `pytest`, the test files can still be executed
directly by any equivalent minimal runner that resolves `test_*` functions
and `@pytest.fixture`-decorated dependencies by name.

## A note on tests/test_import_safety.py

This file used to verify the project's lazy-import contract *dynamically*:
monkeypatching `builtins.__import__` to simulate a broken `sklearn`, and
deleting entries from `sys.modules` to force fresh re-imports of project
packages. That approach mutated process-wide interpreter state in ways
that were not fully undone by the end of the test, and it destabilized
unrelated tests that ran afterward in the same `pytest` session (observed
as spurious `ERROR`s in `tests/test_motion_planner.py`'s fixture and a
`FAILED` result in `tests/test_pipeline_integration.py`, both of which run
alphabetically right after `test_import_safety.py`). It has since been
rewritten to check the same invariant statically via `ast` source
inspection, with no runtime side effects — see the module docstring in
`tests/test_import_safety.py` for details. The underlying scikit-learn
dependency that originally motivated this test has also been removed
entirely from `planning/ik_neural_net.py` (see that module's docstring),
so this class of bug can no longer occur in this project regardless of the
state of any `sklearn`/`pandas` installation on the host machine.

