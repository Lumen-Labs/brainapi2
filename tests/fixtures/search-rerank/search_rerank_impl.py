_predict = None


def set_predict(fn):
    global _predict
    _predict = fn


def rerank(query, candidates, k):
    pairs = [(query, str(item.get("text") or "")) for item in candidates]
    if _predict is None:
        scores = [float(len(text)) for _, text in pairs]
    else:
        scores = list(_predict(pairs))
    ranked = sorted(zip(candidates, scores), key=lambda item: item[1], reverse=True)
    return [{**item, "score": score} for item, score in ranked[:k]]
