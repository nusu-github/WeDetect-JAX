"""Pytest session setup: virtual 8-CPU topology & strict JAX runtime invariant guards."""

import tempfile
from collections.abc import Iterator
from pathlib import Path

import jax

# Must execute BEFORE any XLA backend initialization so bare `pytest` always sees 8 devices.
jax.config.update("jax_num_cpu_devices", 8)
_XLA_TEST_CACHE = Path(tempfile.gettempdir()) / "wedetect_jax_pytest_xla_cache"
_XLA_TEST_CACHE.mkdir(parents=True, exist_ok=True)
jax.config.update("jax_compilation_cache_dir", str(_XLA_TEST_CACHE))
jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)

import pytest  # noqa: E402

import wedetect_jax  # noqa: E402, F401


@pytest.fixture(autouse=True)
def jax_strict_test_guards() -> Iterator[None]:
    """Enforce tracer-leak, PRNG key-reuse, and explicit rank-promotion checks on every test."""
    with (
        jax.check_tracer_leaks(True),
        jax.debug_key_reuse(True),
        jax.numpy_rank_promotion("raise"),
    ):
        yield


@pytest.fixture
def disallow_implicit_transfers() -> Iterator[None]:
    """Opt-in fixture enforcing zero implicit host-device or cross-device array transfers."""
    with jax.transfer_guard("disallow"):
        yield
