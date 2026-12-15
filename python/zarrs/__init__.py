from ._internal import __version__
from .pipeline import ZarrsCodecPipeline as _ZarrsCodecPipeline
from .utils import DiscontiguousArrayError, UnsupportedVIndexingError


# Need to do this redirection so people can access the pipeline as `zarrs.ZarrsCodecPipeline` instead of `zarrs.pipeline.ZarrsCodecPipeline`
class ZarrsCodecPipeline(_ZarrsCodecPipeline):
    """A zarr-python codec pipeline backed by the zarrs Rust crate.

    Enable it via :data:`zarr.config` instead of instantiating it:

    .. code-block:: python

        zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"})

    Its API beyond what zarr-python requires is not guaranteed to be stable.
    """


__all__ = [
    "ZarrsCodecPipeline",
    "DiscontiguousArrayError",
    "UnsupportedVIndexingError",
    "__version__",
]
