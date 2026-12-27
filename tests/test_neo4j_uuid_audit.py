from src.lib.neo4j.client import Neo4jClient


class _Record(dict):
    def get(self, key, default=None):
        return super().get(key, default)


class _Result:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, duplicates):
        self.duplicates = duplicates
        self.queries = []

    def execute_query(self, query, database_=None):
        self.queries.append(query)
        if "count(*)" in query and "MATCH (n)" in query:
            return _Result([_Record(item) for item in self.duplicates.get("nodes", [])])
        if "count(*)" in query and "MATCH ()-[r]->()" in query:
            return _Result([
                _Record(item) for item in self.duplicates.get("relationships", [])
            ])
        if "CALL db.labels()" in query:
            return _Result([_Record({"label": "PERSON"})])
        if "CALL db.relationshipTypes()" in query:
            return _Result([_Record({"relationshipType": "KNOWS"})])
        return _Result([])


def _client(duplicates):
    client = Neo4jClient.__new__(Neo4jClient)
    client.driver = _Driver(duplicates)
    return client


def test_uuid_constraints_are_added_when_audit_is_clean():
    client = _client({"nodes": [], "relationships": []})
    client._ensure_uuid_constraints("brainone")
    joined = "\n".join(client.driver.queries)
    assert "REQUIRE n.uuid IS UNIQUE" in joined
    assert "REQUIRE r.uuid IS UNIQUE" in joined
    assert "ON (n.uuid)" in joined
    assert "ON (r.uuid)" in joined


def test_duplicate_uuids_are_reported_and_not_merged():
    client = _client({
        "nodes": [{"uuid": "dup-node", "copies": 2}],
        "relationships": [{"uuid": "dup-rel", "copies": 2}],
    })
    found = client.audit_duplicate_uuids("brainone")
    assert found["nodes"] == [{"uuid": "dup-node", "copies": 2}]
    assert found["relationships"] == [{"uuid": "dup-rel", "copies": 2}]
    client._ensure_uuid_constraints("brainone")
    joined = "\n".join(client.driver.queries)
    assert "REQUIRE n.uuid IS UNIQUE" not in joined
    assert "REQUIRE r.uuid IS UNIQUE" not in joined
    assert "DELETE" not in joined
    assert "MERGE" not in joined
