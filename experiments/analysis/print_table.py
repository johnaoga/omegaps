#!/usr/bin/env python3
"""Print Table 1 results from a CSV file."""
import sys
import csv

def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "experiments/results/table1.csv"
    rows = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if not rows:
        print("No results found.")
        return

    # Print a simple text table
    headers = list(rows[0].keys())
    col_widths = {h: max(len(h), max(len(r[h]) for r in rows)) for h in headers}
    sep = "  ".join("-" * col_widths[h] for h in headers)
    header_line = "  ".join(h.ljust(col_widths[h]) for h in headers)
    print(header_line)
    print(sep)
    for row in rows:
        print("  ".join(row[h].ljust(col_widths[h]) for h in headers))

if __name__ == "__main__":
    main()
