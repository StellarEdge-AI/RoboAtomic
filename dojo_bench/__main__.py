"""Allow `python -m dojo_bench`."""
import sys
from dojo_bench.cli import main

if __name__ == "__main__":
    sys.exit(main())
