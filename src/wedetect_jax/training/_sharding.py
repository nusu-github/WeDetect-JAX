"""SPMD data-parallel sharding utilities built on ``jax.make_mesh`` and Explicit Sharding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.sharding import AbstractMesh, AxisType, Mesh, NamedSharding, PartitionSpec

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

T = TypeVar("T")


def is_explicit_mesh(obj: Mesh | AbstractMesh | DataParallelMesh | jax.Array | None) -> bool:
    """Return ``True`` if ``obj`` (or an array's sharding mesh) uses ``AxisType.Explicit``."""
    if obj is None:
        return False
    if isinstance(obj, DataParallelMesh):
        return obj.is_explicit
    mesh: Any
    if isinstance(obj, (Mesh, AbstractMesh)):
        mesh = obj
    else:
        sharding = jax.typeof(obj).sharding
        mesh = getattr(sharding, "mesh", None)
    if mesh is None:
        return False
    return any(axis_type is AxisType.Explicit for axis_type in mesh.axis_types)


@dataclass(frozen=True, slots=True)
class DataParallelMesh:
    """1D data-parallel SPMD mesh sharding batches across devices and replicating state.

    Defaults to JAX ``AxisType.Explicit`` sharding where array shardings are tracked
    statically in JAX's type system (``jax.typeof(x).sharding``). Works identically on
    single-device CPU/GPU, multi-GPU nodes, multi-host pods, and simulated multi-device
    CPU runs (``XLA_FLAGS=--xla_force_host_platform_device_count=N``).

    Attributes:
        mesh: Underlying ``jax.sharding.Mesh`` over the participating devices.
        axis_name: Name of the data-parallel mesh axis (default ``"data"``).
        replicated: ``NamedSharding`` replicating arrays across all mesh devices.
        batch_sharded: ``NamedSharding`` partitioning leading axis 0 across ``axis_name``.
    """

    mesh: Mesh
    axis_name: str
    replicated: NamedSharding
    batch_sharded: NamedSharding

    @classmethod
    def create(
        cls,
        devices: Sequence[Any] | None = None,
        *,
        axis_name: str = "data",
        explicit: bool = True,
    ) -> DataParallelMesh:
        """Construct a 1D :class:`DataParallelMesh` via ``jax.make_mesh``."""
        return create_data_parallel_sharding(devices, axis_name=axis_name, explicit=explicit)

    @property
    def replicated_sharding(self) -> NamedSharding:
        """``NamedSharding`` replicating arrays identically across all devices."""
        return self.replicated

    @property
    def data_sharding(self) -> NamedSharding:
        """``NamedSharding`` sharding leading axis 0 across :attr:`axis_name`."""
        return self.batch_sharded

    @property
    def num_devices(self) -> int:
        """Total number of devices participating in this mesh."""
        return self.mesh.size

    @property
    def num_local_devices(self) -> int:
        """Number of devices in this mesh addressable by the current JAX process."""
        local_ids = {d.id for d in jax.local_devices()}
        return sum(1 for d in self.mesh.devices.flat if d.id in local_ids)

    @property
    def is_explicit(self) -> bool:
        """Return ``True`` when the mesh uses ``AxisType.Explicit`` sharding."""
        return any(axis_type is AxisType.Explicit for axis_type in self.mesh.axis_types)

    def replicate_state(self, pytree: T) -> T:
        """Place every array leaf of ``pytree`` onto :attr:`replicated` sharding."""
        return jax.device_put(pytree, self.replicated)

    def replicate_module(self, module: Any) -> None:
        """Replicate all variable arrays inside an NNX module or optimizer in-place."""
        state = nnx.state(module)
        sharded = self.replicate_state(state)
        nnx.update(module, sharded)

    def shard_process_local_batch(
        self,
        batch: dict[str, Any],
        *,
        replicated_keys: Collection[str] = (),
    ) -> dict[str, jax.Array]:
        """Form global sharded ``jax.Array``s from process-local host arrays.

        Uses ``jax.make_array_from_process_local_data`` so each host contributes its
        own local batch slice into a single global array partitioned along axis 0.

        Args:
            batch: Mapping from key names to host arrays.
            replicated_keys: Optional keys placed onto :attr:`replicated` sharding
                instead of axis-0 batch sharding (e.g. shared ``text_embeddings``).

        Raises:
            ValueError: If any sharded array's leading dimension is not divisible by
                :attr:`num_local_devices`.
        """
        rep_keys = set(replicated_keys)
        n_local = max(1, self.num_local_devices)
        sharded: dict[str, jax.Array] = {}
        for key, value in batch.items():
            local_arr = np.asarray(value)
            if local_arr.ndim == 0 or key in rep_keys:
                sharded[key] = jax.make_array_from_process_local_data(self.replicated, local_arr)
                continue
            if local_arr.shape[0] % n_local != 0:
                msg = (
                    f"Process-local batch tensor '{key}' leading dimension ({local_arr.shape[0]}) "
                    f"must be divisible by local mesh device count ({n_local})."
                )
                raise ValueError(msg)
            sharded[key] = jax.make_array_from_process_local_data(self.batch_sharded, local_arr)
        return sharded

    def shard_batch(
        self,
        batch: dict[str, Any],
        *,
        replicated_keys: Collection[str] = (),
    ) -> dict[str, jax.Array]:
        """Convert batch arrays to device-sharded ``jax.Array``s partitioned along axis 0.

        In multi-host runs (``jax.process_count() > 1``), delegates to
        :meth:`shard_process_local_batch`. In single-host runs, places global arrays onto
        :attr:`batch_sharded` (or :attr:`replicated` for scalars and ``replicated_keys``)
        via ``jax.device_put``.

        Args:
            batch: Mapping from key names to NumPy or JAX arrays.
            replicated_keys: Optional keys placed onto :attr:`replicated` sharding.

        Raises:
            ValueError: If any sharded array's leading dimension is not divisible by
                :attr:`num_devices`.
        """
        if jax.process_count() > 1:
            return self.shard_process_local_batch(batch, replicated_keys=replicated_keys)

        rep_keys = set(replicated_keys)
        n_dev = self.num_devices
        sharded: dict[str, jax.Array] = {}
        for key, value in batch.items():
            arr = jnp.asarray(value)
            if arr.ndim == 0 or key in rep_keys:
                sharded[key] = jax.device_put(arr, self.replicated)
                continue
            if arr.shape[0] % n_dev != 0:
                msg = (
                    f"Batch tensor '{key}' leading dimension ({arr.shape[0]}) "
                    f"must be divisible by mesh device count ({n_dev})."
                )
                raise ValueError(msg)
            sharded[key] = jax.device_put(arr, self.batch_sharded)
        return sharded


def create_data_parallel_sharding(
    devices: Sequence[Any] | None = None,
    *,
    axis_name: str = "data",
    explicit: bool = True,
) -> DataParallelMesh:
    """Create a 1D :class:`DataParallelMesh` via ``jax.make_mesh``.

    Args:
        devices: Optional explicit device sequence; defaults to ``jax.devices()``.
        axis_name: Mesh axis name for batch sharding.
        explicit: When ``True`` (default), uses ``AxisType.Explicit``; otherwise
            ``AxisType.Auto``.

    Returns:
        Configured :class:`DataParallelMesh`.

    Raises:
        ValueError: If ``devices`` is empty.
    """
    dev_list = list(jax.devices() if devices is None else devices)
    if not dev_list:
        msg = "At least one JAX device is required to create a DataParallelMesh."
        raise ValueError(msg)
    axis_type = AxisType.Explicit if explicit else AxisType.Auto
    mesh = jax.make_mesh(
        (len(dev_list),),
        (axis_name,),
        axis_types=(axis_type,),
        devices=dev_list,
    )
    return DataParallelMesh(
        mesh=mesh,
        axis_name=axis_name,
        replicated=NamedSharding(mesh, PartitionSpec()),
        batch_sharded=NamedSharding(mesh, PartitionSpec(axis_name)),
    )


def replicated_sharding(mesh: Mesh | DataParallelMesh) -> NamedSharding:
    """Return a replicated ``NamedSharding`` over ``mesh``."""
    if isinstance(mesh, DataParallelMesh):
        return mesh.replicated
    return NamedSharding(mesh, PartitionSpec())


def data_sharding(mesh: Mesh | DataParallelMesh, *, axis_name: str = "data") -> NamedSharding:
    """Return a leading-axis data-parallel ``NamedSharding`` over ``mesh``."""
    if isinstance(mesh, DataParallelMesh):
        return mesh.batch_sharded
    return NamedSharding(mesh, PartitionSpec(axis_name))


def shard_batch(
    mesh: DataParallelMesh,
    batch: dict[str, Any],
    *,
    replicated_keys: Collection[str] = (),
) -> dict[str, jax.Array]:
    """Shard ``batch`` across ``mesh`` along leading axis 0."""
    return mesh.shard_batch(batch, replicated_keys=replicated_keys)


def replicate_module(mesh: DataParallelMesh, module: Any) -> None:
    """Replicate all variable arrays inside an NNX ``module`` or optimizer onto ``mesh``."""
    mesh.replicate_module(module)
