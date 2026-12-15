
"""URSI Core Runtime.

Provider-independent asynchronous execution engine.

Responsibilities:
- Execute registered model adapters.
- Run multiple models concurrently.
- Isolate individual model failures.
- Enforce per-model execution timeouts.
- Preserve model identity and execution metadata.
- Support cancellation without swallowing CancelledError.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Iterable

from ursi.core.interfaces import (
    ModelAdapter,
    ModelExecutionResult,
    ModelIdentity,
    ModelRequest,
    ModelStatus,
)
from ursi.core.registry import ModelRegistry


@dataclass
class RuntimeConfig:
    """Runtime execution configuration."""

    timeout_seconds: float = 120.0
    max_concurrency: int = 8

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")

        if self.max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")


@dataclass
class RuntimeExecution:
    """Detailed result of one model execution."""

    identity: ModelIdentity
    result: ModelExecutionResult | None
    status: ModelStatus
    elapsed_seconds: float
    error: str | None = None
    metadata: dict = field(default_factory=dict)


class ModelRuntime:
    """Executes registered models through the universal adapter interface."""

    def __init__(
        self,
        registry: ModelRegistry,
        config: RuntimeConfig | None = None,
    ) -> None:
        self.registry = registry
        self.config = config or RuntimeConfig()
        self._semaphore = asyncio.Semaphore(
            self.config.max_concurrency
        )

    async def execute(
        self,
        provider: str,
        model: str,
        request: ModelRequest,
    ) -> RuntimeExecution:
        """Execute one registered model with timeout and failure isolation."""

        adapter = self.registry.get(provider, model)

        return await self._execute_adapter(adapter, request)

    async def _execute_adapter(
        self,
        adapter: ModelAdapter,
        request: ModelRequest,
    ) -> RuntimeExecution:
        identity = ModelIdentity(
            provider=adapter.provider_name,
            model=adapter.model_name,
        )

        start = time.monotonic()

        try:
            async with self._semaphore:
                response = await asyncio.wait_for(
                    adapter.generate(request),
                    timeout=self.config.timeout_seconds,
                )

            elapsed = time.monotonic() - start

            execution_result = ModelExecutionResult(
                identity=identity,
                response=response,
                status=response.status,
                execution_metadata={
                    "elapsed_seconds": elapsed,
                    "execution_mode": adapter.execution_mode.value,
                },
            )

            return RuntimeExecution(
                identity=identity,
                result=execution_result,
                status=response.status,
                elapsed_seconds=elapsed,
                metadata=execution_result.execution_metadata,
            )

        except asyncio.CancelledError:
            raise

        except asyncio.TimeoutError:
            elapsed = time.monotonic() - start

            return RuntimeExecution(
                identity=identity,
                result=None,
                status=ModelStatus.TIMEOUT,
                elapsed_seconds=elapsed,
                error=(
                    f"Execution timed out after "
                    f"{self.config.timeout_seconds} seconds"
                ),
            )

        except Exception as exc:
            elapsed = time.monotonic() - start

            return RuntimeExecution(
                identity=identity,
                result=None,
                status=ModelStatus.ERROR,
                elapsed_seconds=elapsed,
                error=f"{type(exc).__name__}: {exc}",
            )

    async def execute_many(
        self,
        targets: Iterable[tuple[str, str]],
        request: ModelRequest,
    ) -> list[RuntimeExecution]:
        """Execute multiple registered models concurrently.

        Results preserve the order of the supplied targets.
        Individual model failures do not abort the batch.
        """

        target_list = list(targets)

        tasks = [
            self.execute(provider, model, request)
            for provider, model in target_list
        ]

        results = await asyncio.gather(
            *tasks,
            return_exceptions=True,
        )

        executions: list[RuntimeExecution] = []

        for (provider, model), result in zip(
            target_list, results
        ):
            if isinstance(result, asyncio.CancelledError):
                raise result

            if isinstance(result, BaseException):
                # This covers lookup/configuration errors occurring
                # before adapter execution begins.
                executions.append(
                    RuntimeExecution(
                        identity=ModelIdentity(
                            provider=provider,
                            model=model,
                        ),
                        result=None,
                        status=ModelStatus.ERROR,
                        elapsed_seconds=0.0,
                        error=f"{type(result).__name__}: {result}",
                    )
                )
            else:
                executions.append(result)

        return executions

    async def health_check(
        self,
        provider: str,
        model: str,
    ) -> ModelStatus:
        """Check the availability of a registered adapter."""

        adapter = self.registry.get(provider, model)

        try:
            return await asyncio.wait_for(
                adapter.health_check(),
                timeout=self.config.timeout_seconds,
            )
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError:
            return ModelStatus.TIMEOUT
        except Exception:
            return ModelStatus.ERROR

    async def health_check_all(self) -> dict[str, ModelStatus]:
        """Check every registered adapter."""

        results = {}

        for identifier in self.registry.list_models():
            provider, model = identifier.split(":", 1)

            results[identifier] = await self.health_check(
                provider,
                model,
            )

        return results
