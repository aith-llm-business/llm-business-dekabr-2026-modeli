"""Измерение качества поиска на размеченных синтетических заявках."""

import argparse
import json
from statistics import mean

from context_search import DEFAULT_K, ROOT, build_context, load_materials


def evaluate(cases, materials, k=DEFAULT_K):
    results = []
    approved_ids = {doc["id"] for doc in materials["documents"] if doc["approved"]}
    for case in cases:
        expected = set(case["expected_ids"])
        if not expected <= approved_ids or expected & set(case["forbidden_ids"]):
            raise ValueError(f"Некорректный эталон в {case['id']}")
        context = build_context(case["request"], materials, k)
        found = [doc["id"] for doc in context["documents"]]
        found_set = set(found)
        missing = expected - found_set
        forbidden = found_set & set(case["forbidden_ids"])
        status_ok = context["status"] == case["expected_status"]
        approved_only = found_set <= approved_ids
        empty_ok = bool(expected) or not found
        passed = status_ok and approved_only and empty_ok and not missing and not forbidden
        recall = len(expected & found_set) / len(expected) if expected else None
        results.append({
            "id": case["id"],
            "category": case["category"],
            "request": case["request"],
            "expected_status": case["expected_status"],
            "status": context["status"],
            "expected_ids": case["expected_ids"],
            "found_ids": found,
            "missing_ids": sorted(missing),
            "forbidden_found": sorted(forbidden),
            "matched_topics": context["topics"],
            "recall": recall,
            "passed": passed,
        })

    positive_recalls = [item["recall"] for item in results if item["recall"] is not None]
    return {
        "k": k,
        "test_count": len(results),
        "positive_count": len(positive_recalls),
        "recall_at_k": mean(positive_recalls) if positive_recalls else None,
        "passed_count": sum(item["passed"] for item in results),
        "passed_rate": sum(item["passed"] for item in results) / len(results),
        "results": results,
    }


def print_summary(report):
    print(f"Проверка сборки контекста (K={report['k']})\n")
    for result in report["results"]:
        verdict = "PASS" if result["passed"] else "FAIL"
        expected = ", ".join(result["expected_ids"]) or "—"
        found = ", ".join(result["found_ids"]) or "—"
        print(f"{result['id']}  {verdict}  {result['status']}")
        print(f"     Эталон: {expected} | Найдено: {found}")

    print("\nИтог проверки")
    print(f"Пройдено тестов: {report['passed_count']}/{report['test_count']}")
    print(f"Доля пройденных: {report['passed_rate']:.2%}")
    recall = report["recall_at_k"]
    print(f"Recall@{report['k']}: {recall:.2%}" if recall is not None else "Recall: —")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true", help="Краткий текстовый отчет")
    args = parser.parse_args()
    cases = json.loads((ROOT / "tests" / "cases.json").read_text(encoding="utf-8"))
    report = evaluate(cases, load_materials())
    if args.summary:
        print_summary(report)
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
