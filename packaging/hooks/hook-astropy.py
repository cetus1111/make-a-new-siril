"""Replaces the hook that ships with pyinstaller-hooks-contrib.

That one imports every astropy submodule to list it, and `astropy.visualization.wcsaxes` needs matplotlib, which this
program does not use and does not install: the build would stop there. Astrokit only needs the FITS reader and the
parts of astropy it depends on, so the plotting and test packages are skipped.
"""

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

_SKIPPED = ("astropy.visualization", "astropy.samp", "astropy.vo")



def _wanted(name: str) -> bool:
    # the packages' own test folders are skipped; `astropy.tests.runner` itself is needed (astropy/__init__ imports it)
    return not name.startswith(_SKIPPED) and (name.startswith("astropy.tests") or ".tests" not in name)


hiddenimports = collect_submodules("astropy", filter=_wanted)
datas = collect_data_files("astropy") + collect_data_files("astropy_iers_data")
# the unit parser reads its generated tables (*_parsetab.py) as files at run time, so they must be copied as data
datas += collect_data_files("astropy", include_py_files=True, includes=["**/*parsetab.py", "**/*lextab.py"])
