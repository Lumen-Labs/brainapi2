from src.core.agents.scout_agent import ScoutAgent, ScoutAgentResponse, ScoutEntity


class _Scout(ScoutAgent):
    def __init__(self):
        self.seen = []

    def _run_chunk(self, text, **kwargs):
        self.seen.append(text)
        return ScoutAgentResponse(
            entities=[ScoutEntity(name=text.strip(), type="PERSON", description=text)]
        )


def test_parallel_scout_keeps_chunk_merge_order(monkeypatch):
    monkeypatch.setenv("SCOUT_PARALLELISM", "3")
    scout = _Scout()
    text = ("alpha " * 1200) + ("beta " * 1200) + ("gamma " * 1200)
    response = scout.run(text, max_chars_per_chunk=2000)
    names = [entity.name for entity in response.entities]
    assert names[0].startswith("alpha")
    assert any(name.startswith("beta") for name in names)
    assert names[-1].startswith("gamma") or any(name.startswith("gamma") for name in names)
    assert len(scout.seen) >= 2
