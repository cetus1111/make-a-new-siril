from astrokit.gui.app import main

if __name__ == "__main__":  # the guard matters: worker processes (spawn) re-import this module
    raise SystemExit(main())
