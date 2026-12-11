"""Stop the import unless exactly one Taichi distribution is installed.

Upstream ``taichi`` and NW_Engine (``nw-engine``, the NumerixWeave engine, a
Taichi fork) install the same ``taichi`` import package. With neither installed
nothing here can run; with both, the second install overwrote files of the
first and the package on disk is a mix of the two. The package imports this module before anything that
imports Taichi, and the check runs once, on that import.

Every NumerixWeave package that imports Taichi ships an identical copy of this
file: libraries may not import each other, and each application imports Taichi
before it imports any library. It uses only the standard library.
"""

from importlib import metadata

_BACKENDS = ("taichi", "nw-engine")


def _installed(name: str) -> bool:
    try:
        metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return False
    return True


def _distribution(package: str) -> str:
    """Distribution name of an import package: ``ticonstit`` -> ``nw-ticonstit``."""
    return package.replace("_", "-") if package.startswith("nw_") else f"nw-{package}"


def check(dist: str) -> None:
    """Raise ImportError unless exactly one of ``taichi`` and ``nw-engine`` is installed.

    ``dist`` is the distribution of the importing package, named in the message.
    """
    found = [name for name in _BACKENDS if _installed(name)]
    if not found:
        raise ImportError(
            f"{dist} needs Taichi, but neither 'taichi' nor 'nw-engine' is installed. "
            "Install the beta bundle 'numerixweave-engine' with the NW_Engine release wheels."
        )
    if len(found) > 1:
        raise ImportError(
            "Both 'taichi' and 'nw-engine' are installed. They provide the same 'taichi' "
            "package and overwrite each other's files, so the installed copy is broken. "
            "Remove stock Taichi (pip uninstall taichi), then reinstall the engine wheel "
            "with pip install --force-reinstall --no-deps followed by its wheel path."
        )


check(_distribution(__name__.rpartition(".")[0]))
