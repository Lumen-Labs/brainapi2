from src.services.api.controllers.retrieve import (
    _PROVENANCE_LOOKUP_CAP,
    _provenance_lookup_ids,
)


def test_passage_hits_are_kept_when_fact_chunks_exceed_provenance_cap():
    fact_ids = [f"fact-{index}" for index in range(_PROVENANCE_LOOKUP_CAP + 15)]
    passage_ids = ["passage-a", "passage-b", "passage-c"]
    ranked = [{"chunk_ids": fact_ids[:40]}, {"chunk_ids": fact_ids[40:]}]
    passage_hits = [(chunk_id, 1.0, f"body-{chunk_id}") for chunk_id in passage_ids]

    lookup_ids = _provenance_lookup_ids(ranked, passage_hits)

    assert len(lookup_ids) == _PROVENANCE_LOOKUP_CAP
    assert lookup_ids[: len(passage_ids)] == passage_ids
    for chunk_id in passage_ids:
        assert chunk_id in lookup_ids
    assert lookup_ids[len(passage_ids) :] == fact_ids[: _PROVENANCE_LOOKUP_CAP - len(passage_ids)]
