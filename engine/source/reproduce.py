#!/usr/bin/env python3
"""Fresh reviewer run only. Selftest never claims a locked scientific environment."""
import sys
from run_reproduce import main
from verify_environment import main as verify
if __name__ == '__main__':
    if any(a.startswith('--resume') for a in sys.argv[1:]):
        print('BLOCKED: reviewer entry requires a fresh run');raise SystemExit(4)
    if '--selftest' not in sys.argv[1:] and '--help' not in sys.argv[1:]:
        if verify():raise SystemExit(4)
    raise SystemExit(main())
