"""Base configuration for all strategies."""

from pydantic import BaseModel, ConfigDict


class Config(BaseModel):
    """Base configuration model for all strategies.

    Each strategy defines a subclass with typed fields for its parameters.
    Pydantic validates values at construction time and ``extra="forbid"``
    rejects unknown keys.
    """

    model_config = ConfigDict(extra="forbid")
