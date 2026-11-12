__version__ = "0.1.0"


def _prepare_frozen_environment() -> None:
    """When the program runs as a packaged .exe, keep Numba's compiled-kernel cache in the user's data folder.

    Numba stores compiled kernels in a `__pycache__` next to the source files. Inside a packaged program that place is
    read-only or thrown away at every start, so every start would compile the kernels again (several seconds). The
    cache folder is chosen before anything imports numba; worker processes import this package too, so they share it.
    """
    import os
    import sys

    if getattr(sys, "frozen", False) and not os.environ.get("NUMBA_CACHE_DIR"):
        from astrokit.settings import data_dir

        os.environ["NUMBA_CACHE_DIR"] = str(data_dir() / "numba_cache")


_prepare_frozen_environment()
