"""Orbax v1 StatefulCheckpointable adapter for Grain DatasetIterator instances."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any

import jax

if TYPE_CHECKING:
    from collections.abc import Awaitable

    import grain


class GrainIteratorCheckpointable:
    """Orbax v1 ``StatefulCheckpointable`` adapter for Grain ``DatasetIterator`` instances.

    Snapshots ``iterator.get_state()`` synchronously on the training thread during save, then
    persists per-process JSON state asynchronously inside Orbax's atomic checkpoint directory so
    background saves never race with subsequent ``next(iterator)`` calls.

    Args:
        iterator: Live Grain ``DatasetIterator`` to save or restore in-place.
    """

    def __init__(self, iterator: grain.DatasetIterator[Any]) -> None:
        self._iterator = iterator

    @staticmethod
    def _state_filename() -> str:
        return f"process_{jax.process_index()}-of-{jax.process_count()}.json"

    async def save(self, directory: Any) -> Awaitable[None]:
        """Snapshot iterator state synchronously and write it asynchronously."""
        raw_state = self._iterator.get_state()
        if isinstance(raw_state, bytes):
            payload = raw_state.decode("utf-8")
            is_bytes = True
        else:
            payload = json.dumps(raw_state, indent=2)
            is_bytes = False
        filename = self._state_filename()
        envelope = json.dumps({"format": "bytes" if is_bytes else "json", "payload": payload})

        async def _background_save() -> None:
            out_dir = await directory.await_creation()
            target = out_dir / filename
            await asyncio.to_thread(target.write_text, envelope)

        return _background_save()

    async def load(self, directory: Any) -> Awaitable[None]:
        """Read per-process iterator state and restore it in-place."""
        filename = self._state_filename()

        async def _background_load() -> None:
            target = directory / filename
            if not await asyncio.to_thread(target.exists):
                msg = f"Grain iterator checkpoint file not found: {target}"
                raise FileNotFoundError(msg)
            raw_text = await asyncio.to_thread(target.read_text)
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict) and "format" in parsed and "payload" in parsed:
                state: Any = (
                    parsed["payload"].encode("utf-8")
                    if parsed["format"] == "bytes"
                    else json.loads(parsed["payload"])
                )
            else:
                state = parsed
            self._iterator.set_state(state)
            start_prefetch = getattr(self._iterator, "start_prefetch", None)
            if callable(start_prefetch):
                start_prefetch()

        return _background_load()
