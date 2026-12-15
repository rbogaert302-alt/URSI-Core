
"""URSI Universal Model Interface.

All participating LLM providers implement this contract.
Provider capability does not imply governance authority.
"""

from dataclasses import dataclass, field
from typing import Any, Protocol
from enum import Enum


class ModelStatus(str, Enum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str


@dataclass
class ModelRequest:
    messages: list[ChatMessage]
    temperature: float = 0.0
    max_tokens: int = 2048
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelResponse:
    provider: str
    model: str
    content: str
    status: ModelStatus = ModelStatus.AVAILABLE
    usage: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelCapabilities:
    streaming: bool = False
    tool_calling: bool = False
    vision: bool = False
    structured_output: bool = False
    local_execution: bool = False


class ModelAdapter(Protocol):
    """Contract required of every URSI model adapter."""

    @property
    def provider_name(self) -> str:
        ...

    @property
    def model_name(self) -> str:
        ...

    @property
    def capabilities(self) -> ModelCapabilities:
        ...

    async def generate(
        self,
        request: ModelRequest
    ) -> ModelResponse:
        ...
