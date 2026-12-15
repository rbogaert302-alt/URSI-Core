
"""
URSI CORE — Universal Model Interface
File: ursi/core/interfaces.py

Purpose:
    Establish a provider-independent contract for all LLM systems
    participating in the Universal Recursive Self-Improvement framework.

Architecture:
    - Provider independence
    - Standardized requests and responses
    - Explicit model capabilities
    - Async execution
    - Structured error handling
    - No implicit governance authority

Status:
    PROPOSED IMPLEMENTATION
    Does not modify the frozen URSI-INFOFLOW-001 specification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable


# ============================================================
# 1. ENUMERATIONS
# ============================================================

class ModelStatus(str, Enum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    ERROR = "error"
    RATE_LIMITED = "rate_limited"
    TIMEOUT = "timeout"


class MessageRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ExecutionMode(str, Enum):
    CLOUD = "cloud"
    LOCAL = "local"
    HYBRID = "hybrid"


# ============================================================
# 2. STANDARDIZED MESSAGE STRUCTURE
# ============================================================

@dataclass(frozen=True)
class ChatMessage:
    """A normalized message exchanged with an LLM."""

    role: MessageRole
    content: str

    def __post_init__(self) -> None:
        if not self.content.strip():
            raise ValueError("Message content cannot be empty.")


# ============================================================
# 3. MODEL REQUEST
# ============================================================

@dataclass
class ModelRequest:
    """Provider-independent LLM request."""

    messages: list[ChatMessage]

    temperature: float = 0.0
    max_tokens: int = 2048

    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.messages:
            raise ValueError("At least one message is required.")

        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("Temperature must be between 0 and 2.")

        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive.")


# ============================================================
# 4. MODEL CAPABILITIES
# ============================================================

@dataclass(frozen=True)
class ModelCapabilities:
    """Explicitly declared provider/model capabilities."""

    streaming: bool = False
    tool_calling: bool = False
    vision: bool = False
    structured_output: bool = False
    embeddings: bool = False
    reasoning: bool = False
    local_execution: bool = False

    supported_parameters: tuple[str, ...] = ()


# ============================================================
# 5. MODEL RESPONSE
# ============================================================

@dataclass
class ModelResponse:
    """Normalized response returned by a model adapter."""

    provider: str
    model: str

    content: str

    status: ModelStatus = ModelStatus.AVAILABLE

    usage: dict[str, int] = field(default_factory=dict)

    metadata: dict[str, Any] = field(default_factory=dict)

    error: str | None = None

    def __post_init__(self) -> None:
        if not self.provider:
            raise ValueError("Provider name is required.")

        if not self.model:
            raise ValueError("Model name is required.")

        if self.status == ModelStatus.ERROR and not self.error:
            raise ValueError("Error responses require an error description.")


# ============================================================
# 6. MODEL ADAPTER CONTRACT
# ============================================================

@runtime_checkable
class ModelAdapter(Protocol):
    """
    Universal interface implemented by every participating LLM.

    Implementations may wrap:
        - OpenAI
        - Anthropic
        - Google Gemini
        - Ollama
        - Hugging Face
        - vLLM
        - Custom inference engines

    This interface provides execution capability only.

    It does NOT grant governance, authorization,
    constitutional, or deployment authority.
    """

    @property
    def provider_name(self) -> str:
        ...

    @property
    def model_name(self) -> str:
        ...

    @property
    def capabilities(self) -> ModelCapabilities:
        ...

    @property
    def execution_mode(self) -> ExecutionMode:
        ...

    async def generate(
        self,
        request: ModelRequest
    ) -> ModelResponse:
        ...

    async def health_check(self) -> ModelStatus:
        ...


# ============================================================
# 7. PROVIDER IDENTIFICATION
# ============================================================

@dataclass(frozen=True)
class ModelIdentity:
    """Unique identification of a registered model."""

    provider: str
    model: str
    version: str = "unspecified"

    @property
    def identifier(self) -> str:
        return f"{self.provider}:{self.model}:{self.version}"


# ============================================================
# 8. EXECUTION RESULT
# ============================================================

@dataclass
class ModelExecutionResult:
    """
    Captures an execution result independently of governance.

    A successful model response is not an approved modification.
    """

    identity: ModelIdentity

    response: ModelResponse | None

    status: ModelStatus

    execution_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status == ModelStatus.AVAILABLE and self.response is None:
            raise ValueError(
                "Successful execution requires a model response."
            )


# ============================================================
# END OF UNIVERSAL MODEL INTERFACE
# ============================================================
