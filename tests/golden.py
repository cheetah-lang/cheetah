import os
import pytest
from pathlib import Path
from typing import Callable

# Directory containing golden test files
GOLDEN_DIR = Path(__file__).parent / "golden"


def golden(func: Callable[..., str]) -> Callable:
    """Decorator to create a golden test from a function that returns a string.

    The function name is used as the golden file name.

    Example:
        @golden
        def test_something():
            return "Expected output"
    """

    def wrapper(request):
        update_golden = request.config.getoption("--update-golden")
        print(f"update_golden: {update_golden}")
        output = func()
        golden_path = GOLDEN_DIR / f"{func.__name__}.golden"

        # Create golden directory if it doesn't exist
        os.makedirs(GOLDEN_DIR, exist_ok=True)

        if update_golden:
            # Update golden file
            golden_path.write_text(output)
            pytest.skip(f"Updated golden file {golden_path}")
        else:
            # Compare with golden file
            if not golden_path.exists():
                pytest.fail(
                    f"Golden file {golden_path} does not exist. Run with --update-golden to create it."
                )

            expected = golden_path.read_text()
            assert output == expected, (
                f"Output does not match golden file {golden_path}\n"
                f"Expected:\n{expected}\n"
                f"Got:\n{output}"
            )

    return wrapper
