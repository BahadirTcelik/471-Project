"""Print a summary and validation messages for one or more case files.

Usage:  python inspect_case.py cases/json/ieee14.json cases/json/ieee300.json
"""

import sys

from loadflow import load_case

for path in sys.argv[1:]:
    net = load_case(path)
    errors, warnings = net.validate()
    print(net.summary())
    for e in errors:
        print("  ERROR:  ", e)
    for w in warnings:
        print("  warning:", w)
