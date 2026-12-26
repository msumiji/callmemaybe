from typing import Literal

from pydantic import BaseModel, ConfigDict


class ParameterDefinition(BaseModel):
    """Definition of a function parameter or return value."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["number", "string"]


class FunctionDefinition(BaseModel):
    """Definition of a callable function."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    parameters: dict[str, ParameterDefinition]
    returns: ParameterDefinition


class TestCase(BaseModel):
    """A test case containing a natural language prompt."""

    model_config = ConfigDict(extra="forbid")

    prompt: str


class FunctionCall(BaseModel):
    """A function call generated from a natural language prompt."""

    model_config = ConfigDict(extra="forbid")

    prompt: str
    name: str
    parameters: dict[str, float | str]
