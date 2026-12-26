import json
from pathlib import Path

from pydantic import TypeAdapter

from src.models import FunctionDefinition, TestCase


def load_function_definitions(
    file_path: str | Path,
) -> list[FunctionDefinition]:
    """Load and validate function definitions from a JSON file."""

    path = Path(file_path)

    data = json.loads(path.read_text(encoding="utf-8"))

    adapter = TypeAdapter(list[FunctionDefinition])

    return adapter.validate_python(data)


def load_test_cases(file_path: str | Path) -> list[TestCase]:
    """Load and validate test cases from a JSON file."""

    path = Path(file_path)

    data = json.loads(path.read_text(encoding="utf-8"))

    adapter = TypeAdapter(list[TestCase])

    return adapter.validate_python(data)
