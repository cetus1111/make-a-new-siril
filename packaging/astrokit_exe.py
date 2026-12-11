"""Start file of the packaged program (what PyInstaller runs): `Astrokit.exe [file] | --selftest [report.txt]`."""

import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()  # a worker process started by the program is this same exe: it must serve its job here
    if "--selftest" in sys.argv:
        from astrokit.selftest import main as selftest

        sys.exit(selftest(sys.argv))
    from astrokit.gui.app import main

    sys.exit(main())
