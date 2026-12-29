from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt
import pytest
from packaging.version import Version
from zarr import __version__ as zarr_version
from zarr import config
from zarr.storage import FsspecStore, LocalStore, MemoryStore, ZipStore

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path
    from typing import Any, Literal

    from zarr.abc.store import Store
    from zarr.core.common import MemoryOrder


@dataclass
class ArrayRequest:
    shape: tuple[int, ...]
    dtype: str
    order: MemoryOrder


@pytest.fixture(autouse=True)
def _setup_codec_pipeline():
    config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"})
    pass


async def parse_store(
    store: Literal["local", "memory", "remote", "zip"], path: Path
) -> LocalStore | MemoryStore | FsspecStore | ZipStore:
    if store == "local":
        return await LocalStore.open(path)
    if store == "memory":
        return await MemoryStore.open()
    if store == "remote":
        return await FsspecStore.open(url=path)
    if store == "zip":
        return await ZipStore.open(path / "zarr.zip")
    raise AssertionError


@pytest.fixture(params=["local"])
async def store(request: pytest.FixtureRequest, tmp_path: Path) -> Store:
    param = request.param
    return await parse_store(param, tmp_path)


@pytest.fixture
def array_fixture(request: pytest.FixtureRequest) -> npt.NDArray[Any]:
    array_request: ArrayRequest = request.param
    return (
        np
        .arange(np.prod(array_request.shape))
        .reshape(array_request.shape, order=array_request.order)
        .astype(array_request.dtype)
    )


# tests that also fail with zarr-python's default codec pipeline
zarr_python_default_codec_pipeline_failures = [
    # vindex with ellipsis, v3
    "test_roundtrip[vindex-2d-contiguous_in_chunk_array-ellipsis-v3]",
    "test_roundtrip[vindex-2d-discontinuous_in_chunk_array-ellipsis-v3]",
    "test_roundtrip[vindex-2d-ellipsis-across_chunks_indices_array-v3]",
    "test_roundtrip[vindex-2d-across_chunks_indices_array-ellipsis-v3]",
    "test_roundtrip[vindex-2d-ellipsis-contiguous_in_chunk_array-v3]",
    "test_roundtrip[vindex-2d-ellipsis-discontinuous_in_chunk_array-v3]",
    "test_roundtrip_read_only_zarrs[vindex-2d-contiguous_in_chunk_array-ellipsis-v3]",
    "test_roundtrip_read_only_zarrs[vindex-2d-discontinuous_in_chunk_array-ellipsis-v3]",
    "test_roundtrip_read_only_zarrs[vindex-2d-ellipsis-across_chunks_indices_array-v3]",
    "test_roundtrip_read_only_zarrs[vindex-2d-across_chunks_indices_array-ellipsis-v3]",
    "test_roundtrip_read_only_zarrs[vindex-2d-ellipsis-contiguous_in_chunk_array-v3]",
    "test_roundtrip_read_only_zarrs[vindex-2d-ellipsis-discontinuous_in_chunk_array-v3]",
    # v2
    "test_roundtrip[vindex-2d-contiguous_in_chunk_array-ellipsis-v2]",
    "test_roundtrip[vindex-2d-discontinuous_in_chunk_array-ellipsis-v2]",
    "test_roundtrip[vindex-2d-ellipsis-across_chunks_indices_array-v2]",
    "test_roundtrip[vindex-2d-across_chunks_indices_array-ellipsis-v2]",
    "test_roundtrip[vindex-2d-ellipsis-contiguous_in_chunk_array-v2]",
    "test_roundtrip[vindex-2d-ellipsis-discontinuous_in_chunk_array-v2]",
    "test_roundtrip_read_only_zarrs[vindex-2d-contiguous_in_chunk_array-ellipsis-v2]",
    "test_roundtrip_read_only_zarrs[vindex-2d-discontinuous_in_chunk_array-ellipsis-v2]",
    "test_roundtrip_read_only_zarrs[vindex-2d-ellipsis-across_chunks_indices_array-v2]",
    "test_roundtrip_read_only_zarrs[vindex-2d-across_chunks_indices_array-ellipsis-v2]",
    "test_roundtrip_read_only_zarrs[vindex-2d-ellipsis-contiguous_in_chunk_array-v2]",
    "test_roundtrip_read_only_zarrs[vindex-2d-ellipsis-discontinuous_in_chunk_array-v2]",
    # need to investigate this one - it seems to fail with the default pipeline
    # but it makes some sense that it succeeds with ours since we fall-back to numpy indexing
    # in the case of a collapsed dimension
    # "test_roundtrip_read_only_zarrs[vindex-2d-contiguous_in_chunk_array-contiguous_in_chunk_array]",
]

# An index array before an ellipsis works with zarr-python 3.5 and later.
# https://github.com/zarr-developers/zarr-python/pull/4595
if Version(zarr_version).release < (3, 5):
    zarr_python_default_codec_pipeline_failures.extend(
        f"{test}[oindex-2d-{index}-ellipsis-v{version}]"
        for test in ("test_roundtrip", "test_roundtrip_read_only_zarrs")
        for index in (
            "contiguous_in_chunk_array",
            "discontinuous_in_chunk_array",
            "across_chunks_indices_array",
        )
        for version in (2, 3)
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: Iterable[pytest.Item]
) -> None:
    for item in items:
        if item.name in zarr_python_default_codec_pipeline_failures:
            xfail_marker = pytest.mark.xfail(
                reason="This test fails with the zarr-python default codec pipeline."
            )
            item.add_marker(xfail_marker)
        if "gpu" in item.keywords and find_spec("cupy") is None:
            item.add_marker(pytest.mark.skip(reason="CuPy is not installed"))
