"""Поиск утвержденных материалов для коммерческого предложения."""

import argparse
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_MATERIALS = ROOT / "data" / "materials.json"
DEFAULT_K = 3

STOP_WORDS = set(
    "а без бы в во для до зависят и из к как ли на нам нас не но о об от по под "
    "при с со у через что это я мы вы наш наша нужны нужен нужна нужно хотим хотите "
    "интересует интересуют пришлите расскажите пожалуйста можете будет какой какая какие сколько".split()
)
GENERAL_TERMS = set(
    "автоматизация автоматизацию бизнес бизнеса процессы процессов предложение кп "
    "коммерческое решение решения сервис проект цена цены цену стоимость стоит стоить бюджет срок сроки "
    "условия тариф кейс кейсы пример примеры опыт результат эффект скидка скидки "
    "описание функции возможности внедрение внедрения запуск запуска бот бота".split()
)


def tokenize(text):
    normalized = text.casefold().replace("ё", "е")
    return set(re.findall(r"[a-zа-я0-9]+", normalized)) - STOP_WORDS


def load_materials(path=DEFAULT_MATERIALS):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_context(request, materials, k=DEFAULT_K):
    """Вернуть до k документов с источниками, статусом и найденными темами."""
    if k < 1:
        raise ValueError("k должно быть положительным числом")

    query_terms = tokenize(request)
    response = {"request": request, "status": "ok", "topics": [], "documents": []}
    if not query_terms or query_terms <= GENERAL_TERMS:
        response["status"] = "needs_clarification"
        return response

    topic_matches = {}
    for topic, keywords in materials["topics"].items():
        matched = set()
        for keyword in keywords:
            keyword_terms = tokenize(keyword)
            if keyword_terms and keyword_terms <= query_terms:
                matched.update(keyword_terms)
        if matched:
            topic_matches[topic] = matched

    response["topics"] = sorted(topic_matches)
    ranked = []
    for document in materials["documents"]:
        topic = document["topic"]
        if not document["approved"] or topic not in topic_matches:
            continue

        keyword_hits = query_terms & tokenize(" ".join(document["keywords"]))
        title_hits = query_terms & tokenize(document["title"])
        text_hits = query_terms & tokenize(document["text"])
        topic_hits = topic_matches[topic]
        # Предмет запроса и явно размеченные ключевые слова важнее упоминания
        # термина в произвольном месте документа.
        score = 3 * len(topic_hits) + 3 * len(keyword_hits) + 2 * len(title_hits) + len(text_hits)
        ranked.append({
            "id": document["id"],
            "title": document["title"],
            "type": document["type"],
            "text": document["text"],
            "score": score,
            "matched_terms": sorted(topic_hits | keyword_hits | title_hits | text_hits),
        })

    ranked.sort(key=lambda result: (-result["score"], result["id"]))
    response["documents"] = ranked[:k]
    if not ranked:
        response["status"] = "no_match"
    return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", help="Текст заявки с сайта")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="Максимум документов")
    parser.add_argument("--materials", type=Path, default=DEFAULT_MATERIALS)
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k должно быть положительным числом")
    result = build_context(args.request, load_materials(args.materials), args.k)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
