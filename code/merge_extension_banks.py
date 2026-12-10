"""Add the quadrature banks to the fitted bank catalogue (protocol/recent_extension_banks.json)."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalogue", type=Path, default=ROOT / "protocol/reset_balance_budget_banks.json")
    p.add_argument("--quadrature", type=Path, default=ROOT / "protocol/recent_logquad_banks.json")
    p.add_argument("--out", type=Path, default=ROOT / "protocol/recent_extension_banks.json")
    a = p.parse_args()
    banks = json.loads(a.catalogue.read_text(encoding="utf-8"))
    quadrature = json.loads(a.quadrature.read_text(encoding="utf-8"))["nominal_banks"]
    banks["nominal_banks"].update({f"logquad_{k}": v for k, v in quadrature.items()})
    a.out.write_text(json.dumps(banks, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
