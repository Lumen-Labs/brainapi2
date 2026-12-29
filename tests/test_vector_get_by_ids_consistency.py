"""Undo and fingerprint reads stay Strong; retrieval and ingest keep the default."""

import asyncio
import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from src.adapters.embeddings import VectorStoreAdapter
from src.adapters.interfaces.embeddings import VectorStoreClient
from src.constants.embeddings import Vector
from src.constants.kg import Node, Predicate
from src.core.saving.batch_resolution import existing_mentions, existing_relationships
from src.core.search.entity_info import EventSynergyRetriever
from src.core.search.entity_sibilings import EntitySinergyRetriever
from src.lib.milvus.client import MilvusClient, string_to_int64
from src.lib.postgresql.vectors import PostgreSQLVectorStoreClient
from src.services.api.controllers import retrieve as retrieve_mod


def _consistency_from_call(call):
    """Return the consistency level requested by a get_by_ids call."""
    if "consistency_level" in call.kwargs:
        return call.kwargs["consistency_level"]
    if len(call.args) >= 4:
        return call.args[3]
    return None


def _assert_no_strong(calls):
    """Fail if any recorded get_by_ids call asked for Strong reads."""
    assert calls
    for call in calls:
        assert _consistency_from_call(call) != "Strong"


def test_vector_store_get_by_ids_accepts_optional_consistency_level():
    """Every vector store get_by_ids signature defaults consistency_level to None."""
    clients = (
        VectorStoreClient, MilvusClient, PostgreSQLVectorStoreClient, VectorStoreAdapter,
    )
    for client in clients:
        parameter = inspect.signature(client.get_by_ids).parameters["consistency_level"]
        assert parameter.default is None


def test_milvus_get_by_ids_uses_collection_default_unless_strong_is_requested():
    """Milvus omits consistency_level unless the caller asks for Strong."""
    client = MilvusClient.__new__(MilvusClient)
    milvus = MagicMock()
    milvus.query.return_value = [
        {
            "id": string_to_int64("rel:stable-1"),
            "uuid": "rel:stable-1",
            "embeddings": [0.1],
        }
    ]
    setattr(client, "_get_client", MagicMock(return_value=milvus))
    setattr(client, "_ensure_store", MagicMock())

    client.get_by_ids(["rel:stable-1"], "relationships", "brain-a")
    assert "consistency_level" not in milvus.query.call_args.kwargs

    client.get_by_ids(
        ["rel:stable-1"], "relationships", "brain-a", consistency_level="Strong",
    )
    assert milvus.query.call_args.kwargs["consistency_level"] == "Strong"


def test_postgresql_get_by_ids_accepts_and_ignores_consistency_level():
    """PostgreSQL accepts consistency_level and still runs the same lookup."""
    client = PostgreSQLVectorStoreClient.__new__(PostgreSQLVectorStoreClient)
    setattr(client, "_ensure_store", Mock())
    setattr(client, "_store_table", Mock(return_value="vectors"))
    cursor = MagicMock()
    cursor.fetchall.return_value = []
    connection = MagicMock()
    connection.cursor.return_value.__enter__.return_value = cursor
    connection.cursor.return_value.__exit__.return_value = False
    connect = MagicMock()
    connect.return_value.__enter__.return_value = connection
    connect.return_value.__exit__.return_value = False
    setattr(client, "_connection", connect)

    assert not client.get_by_ids(["rel:1"], "relationships", "brain")
    assert not client.get_by_ids(
        ["rel:1"], "relationships", "brain", consistency_level="Strong",
    )
    assert cursor.execute.call_count == 2


def test_adapter_forwards_strong_and_omits_default_consistency():
    """The adapter forwards Strong and leaves default lookups unchanged."""
    adapter = VectorStoreAdapter()
    store = Mock()
    store.get_by_ids.return_value = []
    adapter.add_client(store)

    adapter.get_by_ids(["rel:1"], "relationships", "brain")
    store.get_by_ids.assert_called_once_with(["rel:1"], "relationships", "brain")

    store.get_by_ids.reset_mock()
    adapter.get_by_ids(
        ["rel:1"], "relationships", "brain", consistency_level="Strong",
    )
    store.get_by_ids.assert_called_once_with(
        ["rel:1"], "relationships", "brain", consistency_level="Strong",
    )


def test_retrieve_neighbors_lookup_does_not_request_strong():
    """Neighbor retrieval looks up vectors with the default consistency level."""
    node = Node(uuid="n1", labels=["PERSON"], name="Ada", properties={"v_id": "v-main"})
    neighbor_vid = "11111111-1111-1111-1111-111111111111"
    neighbor = Node(
        uuid="n2", labels=["PERSON"], name="Lin", properties={"v_id": neighbor_vid},
    )
    predicate = Predicate(uuid="p1", name="KNOWS", description="knows")
    get_by_ids = Mock(return_value=[
        Vector(id=neighbor_vid, embeddings=[1.0, 0.0, 0.0], metadata={"uuid": "n2"}),
    ])

    async def retrieve():
        with (
            patch.object(retrieve_mod.graph_adapter, "get_by_uuid", return_value=node),
            patch.object(
                retrieve_mod.graph_adapter, "get_neighbors",
                side_effect=lambda ids, **_kwargs: (
                    {"n1": [(predicate, neighbor)]} if ids == ["n1"] else {}
                ),
            ),
            patch.object(retrieve_mod.graph_adapter, "get_by_uuids", return_value=[]),
            patch.object(retrieve_mod.vector_store_adapter, "get_by_ids", get_by_ids),
            patch.object(
                retrieve_mod.vector_store_adapter, "search_similar_by_ids",
                return_value={neighbor_vid: []},
            ),
            patch.object(
                retrieve_mod, "_embed_query_vector",
                return_value=Vector(id="q", embeddings=[1.0, 0.0, 0.0], metadata={}),
            ),
            patch.object(retrieve_mod, "cosine_similarity", return_value=0.9),
        ):
            await retrieve_mod.retrieve_neighbors(
                uuid="n1", look_for="friend", brain_id="brain",
            )

    asyncio.run(retrieve())
    _assert_no_strong(get_by_ids.call_args_list)


def test_entity_info_lookup_does_not_request_strong():
    """Entity info scoring looks up relationship vectors with the default level."""
    neighbor = Node(uuid="n2", labels=["PERSON"], name="Lin")
    predicate = Predicate(
        uuid="p1", name="KNOWS", description="knows", properties={"v_id": "v-rel"},
    )
    get_by_ids = Mock(return_value=[
        Vector(id="v-rel", embeddings=[1.0, 0.0], metadata={}),
    ])
    with (
        patch(
            "src.core.search.entity_info.graph_adapter.get_neighbors",
            return_value={"n1": [(predicate, neighbor)]},
        ),
        patch("src.core.search.entity_info.vector_store_adapter.get_by_ids", get_by_ids),
        patch("src.core.search.entity_info.cosine_similarity", return_value=0.8),
    ):
        getattr(EventSynergyRetriever("brain"), "_score_neighbors")("n1", [1.0, 0.0])
    _assert_no_strong(get_by_ids.call_args_list)


def test_entity_siblings_lookups_do_not_request_strong():
    """Sibling retrieval looks up node and relationship vectors with the default level."""
    target = Node(
        uuid="t1", labels=["PERSON"], name="Ada", properties={"v_id": "v-t"},
    )
    seed = Node(
        uuid="s1", labels=["EVENT"], name="Meet", properties={"v_id": "v-s"},
    )
    neighbor = Node(
        uuid="n2", labels=["PERSON"], name="Lin", properties={"v_id": "v-n"},
    )
    rel = Predicate(
        uuid="r1", name="ATTENDED", description="attended",
        properties={"v_id": "v-rel"}, flow_key="flow-1",
    )
    next_rel = Predicate(
        uuid="r2", name="WITH", description="with", properties={"v_id": "v-next"},
    )
    get_by_ids = Mock(side_effect=lambda ids, **_kwargs: [
        Vector(id=str(item), embeddings=[1.0, 0.0, 0.0], metadata={})
        for item in ids
    ])
    search_hit = Vector(id="hit", embeddings=[1.0, 0.0, 0.0], metadata={"uuid": "t1"})

    with (
        patch(
            "src.core.search.entity_sibilings.embeddings_adapter.embed_text",
            return_value=Vector(id="q", embeddings=[1.0, 0.0, 0.0], metadata={}),
        ),
        patch(
            "src.core.search.entity_sibilings.vector_search.search_nodes",
            return_value=[search_hit],
        ),
        patch(
            "src.core.search.entity_sibilings.graph_adapter.get_by_uuid",
            return_value=target,
        ),
        patch(
            "src.core.search.entity_sibilings.graph_adapter.get_neighbors",
            side_effect=lambda ids, **_kwargs: {
                ids[0]: (
                    [(rel, seed)] if ids[0] == "t1"
                    else [(rel, neighbor)]
                )
            },
        ),
        patch(
            "src.core.search.entity_sibilings.graph_adapter.get_nexts_by_flow_key",
            return_value={"r1": [(seed, next_rel, neighbor)]},
        ),
        patch(
            "src.core.search.entity_sibilings.graph_adapter.get_by_uuids",
            return_value=[],
        ),
        patch(
            "src.core.search.entity_sibilings.vector_store_adapter.get_by_ids",
            get_by_ids,
        ),
    ):
        EntitySinergyRetriever("brain").retrieve_sibilings("Ada", "same")

    _assert_no_strong(get_by_ids.call_args_list)
    assert get_by_ids.call_count >= 4


def test_ingest_batch_lookups_do_not_request_strong():
    """Batch mention and relationship resolution keep the default consistency level."""
    node = Node(uuid="n1", labels=["ORG"], name="Acme", properties={"v_id": "v1"})
    tip = Node(uuid="n2", labels=["ORG"], name="Beta")
    predicate = Predicate(
        uuid="p1", name="KNOWS", description="knows",
        properties={"v_id": "rv1"}, direction="out",
    )
    graph = Mock()
    graph.get_by_uuids.return_value = [node]
    graph.find_nodes_by_ckey.return_value = []
    graph.find_nodes_by_alias.return_value = []
    graph.get_by_identification_params.return_value = node
    graph.get_neighbors.return_value = {"n1": [(predicate, tip)]}
    vector = Mock()
    vector.search_vectors.return_value = []
    vector.get_by_ids.return_value = [
        SimpleNamespace(id="v1", embeddings=[0.1, 0.2]),
    ]

    existing_mentions(
        [{"mention_id": "m1", "surface": "Acme", "type": "ORG"}],
        "brain", graph, vector,
    )
    _assert_no_strong(vector.get_by_ids.call_args_list)

    vector.get_by_ids.reset_mock()
    vector.get_by_ids.return_value = [
        SimpleNamespace(id="rv1", embeddings=[0.3, 0.4]),
    ]
    existing_relationships(
        [{"tail_uuid": "n1", "tip_uuid": "n2"}],
        "brain", graph, vector,
    )
    _assert_no_strong(vector.get_by_ids.call_args_list)
