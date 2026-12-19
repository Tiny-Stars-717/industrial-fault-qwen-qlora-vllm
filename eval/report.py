"""Rebuild the metric comparison from public summaries. No inference required."""
import json
from pathlib import Path


def main():
    results = Path(__file__).resolve().parent / "results"
    agent = json.loads((results / "agent_e2e_summary.json").read_text(encoding="utf8"))
    ie = json.loads((results / "ie_summary.json").read_text(encoding="utf8"))
    print("| Run | Agent | Valid JSON | Micro-F1 |")
    print("|---|---:|---:|---:|")
    for label in ("exp0_base", "exp1_ie_qlora", "exp2_joint_qlora"):
        a, b = agent[label], ie[label]
        count = a["total_cases"]
        passed = round(count * a["overall_accuracy"])
        print(f"| {label} | {passed}/{count} | {b['json_valid_rate']:.2%} | {b['micro_f1']:.2%} |")


if __name__ == "__main__":
    main()
