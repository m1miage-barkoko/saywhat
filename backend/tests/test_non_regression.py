"""Non-regression: each bundled recording must score at least as well as its accepted baseline.

A recording counts when tests/data/ holds its reference transcript (same name,
.txt); accepted scores are in tests/data/baseline.json. Slow (real models), so
skipped by default: `uv run pytest -m models`. When a change improves the
scores, accept them with:

    uv run python -m app.benchmark tests/data --update-baseline
"""

import pytest

from app import benchmark
from app.pipeline.errors import ModelNotAvailableError
from tests.conftest import DATA_DIR

pytestmark = pytest.mark.models

CASES = benchmark.find_cases(DATA_DIR)
BASELINE = benchmark.load_baseline(DATA_DIR)


def test_every_reference_recording_has_an_accepted_score():
    assert CASES
    assert {case.name for case in CASES} == BASELINE.keys()


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_no_regression(pipeline, case, tmp_path):
    try:
        result = benchmark.run_case(pipeline, case, tmp_path)
    except ModelNotAvailableError as exc:
        pytest.skip(str(exc))

    assert benchmark.regressions(result, BASELINE[case.name]) == []
