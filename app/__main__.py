"""Allow running `python -m app` as well as `python -m app.py`."""

from app.py import main

if __name__ == "__main__":
    raise SystemExit(main())
