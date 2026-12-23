"""Allow `python -m iqa ...`."""

from iqa.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
