"""Allow ``python -m token_audit``."""

from token_audit.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
