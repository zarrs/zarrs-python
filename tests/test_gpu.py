from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest
import zarr
import zarr.api.asynchronous
from zarr.core.buffer import cpu
from zarr.storage import StorePath

from zarrs import ZarrsCodecPipeline

with contextlib.suppress(ImportError):
    import cupy as cp

if TYPE_CHECKING:
    from pytest_mock import MockerFixture
    from zarr.abc.store import Store
    from zarr.core.buffer import NDArrayLike


class FakeDeviceNDBuffer(cpu.NDBuffer):
    """Stands in for a GPU buffer: its array-like is not a `numpy.ndarray`."""

    def as_ndarray_like(self) -> NDArrayLike:
        return memoryview(self._data)  # type: ignore[return-value]


@pytest.mark.parametrize("method", ["read", "write"])
async def test_non_host_buffer_falls_back(
    store: Store, mocker: MockerFixture, method: Literal["read", "write"]
) -> None:
    """Without CuPy: a non-NumPy buffer goes to the python pipeline, not to Rust (#201)."""
    arr = await zarr.api.asynchronous.create_array(store, shape=(4,), dtype="float32")
    pipeline = arr.codec_pipeline
    assert isinstance(pipeline, ZarrsCodecPipeline)
    # pipelines are frozen dataclasses, so patch the class
    fallback = mocker.patch.object(type(pipeline.python_impl), method)
    buf = FakeDeviceNDBuffer(np.zeros(4, dtype="float32"))

    # without the fallback, Rust would raise a TypeError on the memoryview
    await getattr(pipeline, method)([], buf)

    fallback.assert_called_once_with([], buf, ())


@pytest.mark.gpu
@pytest.mark.parametrize("store", ["local"], indirect=["store"])
def test_gpu_buffer_falls_back(store: Store) -> None:
    """GPU buffers are not supported by zarrs, so the python pipeline is used (#201)."""
    data = np.arange(1000, dtype="float32")
    arr = zarr.create_array(StorePath(store, path="gpu"), data=data, chunks=(100,))
    with zarr.config.enable_gpu():
        arr = zarr.open_array(arr.store_path, mode="r+")
        arr[:10] = cp.zeros(10, dtype="float32")
        result = arr[5:990]
    assert isinstance(result, cp.ndarray)
    expected = data.copy()
    expected[:10] = 0
    np.testing.assert_array_equal(cp.asnumpy(result), expected[5:990])
