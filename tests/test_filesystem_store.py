from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import numpy as np
import pytest
import zarr

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    "direct_io",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(sys.platform != "linux", reason="Linux O_DIRECT"),
        ),
    ],
)
@pytest.mark.parametrize("shards", [None, (4,)], ids=["chunk", "shard"])
def test_filesystem_write_preserves_value_after_interruption(
    *, tmp_path: Path, direct_io: bool, shards: tuple[int] | None
) -> None:
    path = tmp_path / "array"
    values = np.arange(4, dtype=np.int32)
    with zarr.config.set(
        {
            "codec_pipeline.strict": True,
            "codec_pipeline.atomic_writes": True,
            "codec_pipeline.direct_io": direct_io,
        }
    ):
        array = zarr.create_array(
            path,
            shape=(4,),
            chunks=(2,) if shards else (4,),
            shards=shards,
            dtype="int32",
        )
        array[:] = values
        chunk = path / "c" / "0"
        temporary_chunk = chunk.with_suffix(".tmp")
        original_bytes = chunk.read_bytes()
        assert not temporary_chunk.exists()

        temporary_chunk.write_bytes(b"interrupted")
        with pytest.raises(
            RuntimeError, match=r"temporary key c/0\.tmp already exists"
        ):
            array[:2] = values[:2] + 10
        assert chunk.read_bytes() == original_bytes
        assert temporary_chunk.read_bytes() == b"interrupted"
        np.testing.assert_array_equal(array[:], values)

        temporary_chunk.unlink()
        array[:2] = values[:2] + 10
        assert not temporary_chunk.exists()
        np.testing.assert_array_equal(array[:], [10, 11, 2, 3])


def test_filesystem_atomic_writes_default_to_disabled(tmp_path: Path) -> None:
    path = tmp_path / "array"
    with zarr.config.set({"codec_pipeline.strict": True}):
        array = zarr.create_array(path, shape=(4,), chunks=(4,), dtype="int32")
        array[:] = [0, 1, 2, 3]
        temporary_chunk = path / "c" / "0.tmp"
        temporary_chunk.write_bytes(b"independent")
        array[:] = [4, 5, 6, 7]
        assert temporary_chunk.read_bytes() == b"independent"
        np.testing.assert_array_equal(array[:], [4, 5, 6, 7])
