from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

from xllm_regression.io import write


def report(root: Path, summary: dict) -> None:
    write(root / "summary.json", summary)
    suite = ElementTree.Element("testsuite", name="xllm-regression", tests=str(len(summary["cases"])))
    lines = ["# xLLM regression", "", f"Status: {summary['status']}", "", "| Case | Status | Detail |", "|---|---|---|"]
    failures = 0
    skipped = 0
    for case in summary["cases"]:
        node = ElementTree.SubElement(suite, "testcase", name=case["case_id"])
        if case["status"] == "CAPTURED":
            skipped += 1
            ElementTree.SubElement(node, "skipped", message="No baseline comparison")
        elif case["status"] != "PASS":
            failures += 1
            ElementTree.SubElement(node, "failure", message=case["status"]).text = case.get("detail", "")
        detail = case.get("detail", "").replace("|", "/").replace("\n", " ")
        lines.append(f"| {case['case_id'][:16]} | {case['status']} | {detail} |")
    suite.set("failures", str(failures))
    suite.set("skipped", str(skipped))
    ElementTree.ElementTree(suite).write(root / "junit.xml", encoding="utf-8", xml_declaration=True)
    date = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d")
    (root / f"{date}_regression_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
