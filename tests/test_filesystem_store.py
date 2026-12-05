from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import zarr

if TYPE_CHECKING:
    from pathlib import Path


def test_filesystem_write_preserves_chunk_after_interrupted_write(
    tmp_path: Path,
) -> None:
    path = tmp_path / "array"
    with zarr.config.set({"codec_pipeline.strict": True}):
        array = zarr.create_array(path, shape=(4,), chunks=(4,), dtype="int32")
    values = np.arange(4, dtype=np.int32)
    array[:] = values
    chunk = path / "c" / "0"
    temporary_chunk = chunk.with_suffix(".tmp")
    original_bytes = chunk.read_bytes()
    assert not temporary_chunk.exists()

    temporary_chunk.write_bytes(b"interrupted")
    with pytest.raises(RuntimeError, match=r"temporary key c/0\.tmp already exists"):
        array[:] = values + 10
    assert chunk.read_bytes() == original_bytes
    assert temporary_chunk.read_bytes() == b"interrupted"
    np.testing.assert_array_equal(array[:], values)

    temporary_chunk.unlink()
    array[:] = values + 10
    assert not temporary_chunk.exists()
    np.testing.assert_array_equal(array[:], values + 10)
