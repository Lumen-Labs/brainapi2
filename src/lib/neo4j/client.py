"""
File: /client.py
Created Date: Sunday October 19th 2025
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Monday February 2nd 2026 10:02:37 pm
Modified By: Christian Nonis <alch.infoemail@gmail.com>
-----
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import os
import re
import threading
import time
from typing import Any, Dict, List, Literal, Optional, Tuple, TypedDict
from neo4j import GraphDatabase
from neo4j.exceptions import ClientError
from src.adapters.interfaces.embeddings import VectorStoreClient
from src.adapters.interfaces.graph import GraphClient, PredicateWithFlowKey
from src.config import config
from src.constants.kg import (
    GraphSummary,
    IdentificationParams,
    Node,
    NodeDict,
    Predicate,
    PredicateDict,
    SearchEntitiesResult,
    SearchRelationshipsResult,
    Triple,
)
from src.utils.logging import log
from src.utils.serialization.data import always_dict


class Neo4jClient(GraphClient):
    """
    Neo4j client with support for multiple databases.
    """

    def __init__(self):
        driver = GraphDatabase.driver(
            f"bolt://{config.neo4j.host}:{config.neo4j.port}",
            auth=(config.neo4j.username, config.neo4j.password),
            connection_timeout=30,
            max_connection_lifetime=300,
            connection_acquisition_timeout=60,
            warn_notification_severity="OFF",
            notifications_min_severity="OFF",
        )
        resolve_db = self._database_name

        class _Driver:
            def __init__(self, inner):
                self._inner = inner

            def execute_query(self, *args, **kwargs):
                database = kwargs.get("database_")
                if database:
                    kwargs["database_"] = resolve_db(database)
                return self._inner.execute_query(*args, **kwargs)

            def __getattr__(self, name):
                return getattr(self._inner, name)

        self.driver = _Driver(driver)

    def _database_name(self, database: str) -> str:
        override = getattr(config.neo4j, "single_database", None)
        if override and database not in {"system", override}:
            return override
        return database

    def _shared_database(self) -> bool:
        return bool(getattr(config.neo4j, "single_database", None))

    def _shared_brain_clause(self, *aliases: str) -> str:
        if not self._shared_database() or not aliases:
            return ""
        return " AND " + " AND ".join(
            f"{alias}.brain_id = $brain_id" for alias in aliases
        )

    def _query_params(self, brain_id: str, **params: Any) -> dict[str, Any]:
        if self._shared_database():
            params["brain_id"] = brain_id
        return params

    def execute_operation(self, operation: str, brain_id: str) -> Any:
        """
        Execute a Neo4j operation with database override.
        """
        db = brain_id
        return self.driver.execute_query(operation, database_=db)

    def ensure_database(self, database: str) -> None:
        """
        Ensure a database exists.
        """
        if self._verify_database_accessible(database):
            return

        try:
            self.driver.execute_query(
                "CREATE DATABASE $name",
                parameters_={"name": database},
                database_="system",
            )
        except Exception as e:
            error_msg = str(e).lower()
            if (
                "already exists" in error_msg
                or "not supported in community edition" in error_msg
                or "unsupported administration command" in error_msg
            ):
                pass
            else:
                raise

        retries = 0
        max_wait_retries = 30
        while retries < max_wait_retries:
            if self._verify_database_accessible(database):
                return
            time.sleep(0.2)
            retries += 1

        if not self._verify_database_accessible(database):
            raise RuntimeError(
                f"Database '{database}' could not be created or is not accessible. "
                "If using Neo4j Community Edition, you can only use the default 'neo4j' database."
            )

    def clear_brain_data(self, brain_id: str) -> None:
        if not self._verify_database_accessible(brain_id):
            return
        if self._shared_database():
            self.driver.execute_query(
                "MATCH (node {brain_id: $brain_id}) DETACH DELETE node",
                parameters_={"brain_id": brain_id},
                database_=brain_id,
            )
            return
        self.driver.execute_query(
            "MATCH (node) DETACH DELETE node",
            database_=brain_id,
        )

    def _verify_database_accessible(self, database: str) -> bool:
        """
        Verify that a database is accessible by executing a simple query.
        """
        try:
            self.driver.execute_query("RETURN 1 AS test", database_=database)
            return True
        except ClientError as e:
            error_code = getattr(e, "code", None)
            if error_code == "Neo.ClientError.Database.DatabaseNotFound":
                return False
            raise

    def _execute_query_with_retry(
        self,
        query: str,
        database: str,
        max_retries: int = 3,
        retry_delay: float = 0.1,
        parameters: Optional[dict] = None,
    ):
        """
        Execute a query with retry logic for DatabaseNotFound errors.
        Verifies database accessibility instead of using sleep.
        """
        last_exception = None
        for attempt in range(max_retries):
            try:
                return self.driver.execute_query(
                    query, parameters_=parameters or {}, database_=database
                )
            except ClientError as e:
                error_code = getattr(e, "code", None)
                if error_code == "Neo.ClientError.Database.DatabaseNotFound":
                    last_exception = e
                    if attempt < max_retries - 1:
                        self.ensure_database(database)
                        retries = 0
                        while retries < 10 and not self._verify_database_accessible(
                            database
                        ):
                            time.sleep(retry_delay)
                            retries += 1
                        continue
                raise
        if last_exception:
            raise last_exception

    @property
    def graphdb_type(self) -> str:
        """
        Get the type of graph database.
        """
        return "neo4j"

    @property
    def graphdb_description(self) -> str:
        """
        Get the description of the graph database.
        It is used to let the agent know which syntax to use.
        """
        return "The graph database is Neo4j. Cyphter is the language used to operate with it."

    def _clean_labels(self, labels: list[str]) -> list[str]:
        """
        Clean a label to be used in a Cypher query.
        """
        return [re.sub(r"\W", "_", str(label).upper()) for label in labels]

    def _escape_identifier(self, name: str) -> str:
        """
        Backtick-quote a label or relationship type after checking it only holds word characters.
        """
        if not isinstance(name, str) or not re.fullmatch(r"\w+", name):
            raise ValueError(f"Invalid graph identifier: {name!r}")
        return f"`{name}`"

    def _label_expression(self, labels: list[str]) -> str:
        """
        Build a safe `A:B` label (or relationship type) expression from raw labels.
        """
        cleaned = [label for label in self._clean_labels(labels or []) if label]
        if not cleaned:
            raise ValueError("At least one label is required")
        return ":".join(self._escape_identifier(label) for label in cleaned)

    def _clean_property_key(self, property_key: str) -> str:
        """
        Clean a property key to be used in a Cypher query.
        """
        words = property_key.split()
        return words[0].lower() + "".join(word.capitalize() for word in words[1:])

    def _property_key(self, property_key: str) -> str:
        """
        Normalize a property key; the result is passed as query data, never as Cypher text.
        """
        return self._clean_property_key(str(property_key).strip("`"))

    @staticmethod
    def _param_value(value: Any) -> Any:
        """
        Convert a value to a Neo4j-storable parameter, keeping scalar lists intact.
        """
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, list):
            return [Neo4jClient._param_value(item) for item in value]
        return str(value)

    def add_nodes(
        self,
        nodes: list[Node],
        brain_id: str,
        identification_params: Optional[dict] = None,
        metadata: Optional[dict] = None,
    ) -> list[Node] | str:
        """
        Insert multiple nodes into the specified brain's graph and return representations of the created nodes.

        Ensures the target database exists, merges or creates each node by its identification properties (at minimum the node's name), sets node properties and standard attributes (description, happened_at, last_updated, metadata, observations, polarity, and uuid), and retries on transient database-not-found errors.

        Parameters:
            identification_params (dict, optional): Additional property keys and values used to identify (MERGE) nodes besides name; keys will be normalized to property-style keys.
            metadata (dict, optional): Metadata to attach to each node; this metadata is merged with any existing node.metadata for the returned Node objects.

        Returns:
            list[Node]: A list of Node objects representing the added nodes. Each returned Node preserves the original node fields and has its metadata set to the merge of the node's own metadata and the provided `metadata`.
        """
        results = []
        self.ensure_database(brain_id)

        for node in nodes:
            if not node.uuid:
                raise ValueError("Node uuid is required for upsert")

            merged_metadata = {**(metadata or {}), **(node.metadata or {})}
            all_properties = {
                **(node.properties or {}),
                "metadata": merged_metadata or None,
                "name": node.name,
            }

            if identification_params:
                for key, value in identification_params.items():
                    normalized_key = self._clean_property_key(key)
                    if normalized_key not in {"uuid", "name"}:
                        all_properties[normalized_key] = value

            attributes = [
                "description",
                "happened_at",
                "last_updated",
                "metadata",
                "observations",
                "polarity",
            ]

            for attr in attributes:
                if attr == "metadata":
                    continue
                if getattr(node, attr, None) is not None:
                    all_properties[attr] = getattr(node, attr)

            plain_properties: dict[str, Any] = {}
            parameters: dict[str, Any] = {"uuid": node.uuid}
            property_assignments = ["n += $props"]
            for key, value in all_properties.items():
                param_value = self._param_value(value)
                if key == "description":
                    parameters["description"] = param_value
                    property_assignments.append(
                        "n.description = CASE "
                        "WHEN n.description IS NULL OR n.description = '' THEN $description "
                        "WHEN $description IS NULL OR $description = '' THEN n.description "
                        "WHEN toLower(n.description) CONTAINS toLower($description) THEN n.description "
                        "WHEN toLower($description) CONTAINS toLower(n.description) THEN $description "
                        "ELSE n.description + ' | ' + $description END"
                    )
                elif key in {"source_chunk_ids", "aliases", "ingest_task_ids"}:
                    parameters[key] = param_value if param_value is not None else []
                    property_assignments.append(
                        f"n.{key} = coalesce(n.{key}, []) + "
                        f"[x IN coalesce(${key}, []) WHERE NOT x IN coalesce(n.{key}, [])]"
                    )
                else:
                    plain_properties[self._property_key(key)] = param_value
            if self._shared_database():
                plain_properties["brain_id"] = brain_id
                parameters["brain_id"] = brain_id
            parameters["props"] = plain_properties

            properties_set = f"{', '.join(property_assignments)}"

            labels_expression = self._label_expression(node.labels)
            merge_key = (
                "{uuid: $uuid, brain_id: $brain_id}"
                if self._shared_database()
                else "{uuid: $uuid}"
            )
            cypher_query = f"""
    MERGE (n:{labels_expression} {merge_key})
    SET {properties_set}
    RETURN n
            """
            try:
                result = self._execute_query_with_retry(
                    cypher_query, brain_id, parameters=parameters
                )
                results.append(result)
            except Exception as e:
                print(f"Error adding node: {e} - {cypher_query}")
                raise

        return [
            Node(
                uuid=node.uuid,
                labels=node.labels,
                name=node.name,
                description=node.description,
                properties=node.properties,
                metadata={**(node.metadata or {}), **(metadata or {})},
            )
            for node in nodes
        ]

    def add_relationship(
        self,
        subject: Node,
        predicate: Predicate,
        to_object: Node,
        brain_id: str,
    ) -> str:
        """
        Create or update a relationship of the given predicate type between two existing nodes and set relationship attributes.

        Matches the source node by its labels and name (from `subject`) and the target node by its labels and name (from `to_object`), merges a relationship of type `predicate.name` between them, and sets relationship fields (including `uuid`, `description`, `v_id`, and any provided `properties`, `happened_at`, `flow_key`, `last_updated`) from the supplied `predicate`, `subject`, and `to_object` objects. Ensures the target database exists before executing the query.

        Parameters:
                subject (Node): Source node whose labels and `name` are used to find the relationship start.
                predicate (Predicate): Relationship descriptor whose `name` determines the relationship type and whose fields supply relationship attributes to set.
                to_object (Node): Target node whose labels and `name` are used to find the relationship end.
                brain_id (str): Database name to run the query against.

        Returns:
                query_result: The raw result returned by the Neo4j driver for the executed Cypher query.
        """

        objects = [subject, to_object, predicate]
        attributes = [
            "properties",
            "description",
            "happened_at",
            "flow_key",
            "last_updated",
            "amount",
        ]

        if not subject.uuid or not to_object.uuid or not predicate.uuid:
            raise ValueError("Subject, object, and predicate uuids are required for upsert")

        extra_properties: dict[str, Any] = {}
        for obj in objects:
            for attr in attributes:
                value = getattr(obj, attr, None)
                if value:
                    extra_properties[attr] = self._param_value(value)

        rel_type = self._label_expression([predicate.name])
        subj_labels = self._label_expression(subject.labels)
        obj_labels = self._label_expression(to_object.labels)
        row = {
            "subject_uuid": subject.uuid,
            "object_uuid": to_object.uuid,
            "predicate_uuid": predicate.uuid,
            "description": self._param_value(predicate.description),
            "v_id": self._param_value((predicate.properties or {}).get("v_id")),
            "flow_key": self._param_value(predicate.flow_key),
            "extra_properties": extra_properties,
        }
        batch = getattr(self, "_rel_batch", None)
        if batch is not None and getattr(batch, "active", False):
            groups = getattr(batch, "groups", None)
            if groups is None:
                batch.groups = {}
                groups = batch.groups
            groups.setdefault((subj_labels, obj_labels, rel_type), []).append(row)
            return ""

        brain_a = self._shared_brain_clause("a")
        brain_b = self._shared_brain_clause("b")
        cypher_query = f"""
        MATCH (a:{subj_labels} {{uuid: $subject_uuid}})
        MATCH (b:{obj_labels} {{uuid: $object_uuid}})
        WHERE 1 = 1{brain_a}{brain_b}
        MERGE (a)-[r:{rel_type} {{uuid: $predicate_uuid}}]->(b)
        SET r['description'] = $description,
            r['v_id'] = $v_id,
            r['flow_key'] = $flow_key
        SET r += $extra_properties
        RETURN a, b, r
        """
        parameters = dict(row)
        if self._shared_database():
            parameters["brain_id"] = brain_id

        self.ensure_database(brain_id)
        result = self.driver.execute_query(
            cypher_query, parameters_=parameters, database_=brain_id
        )
        return result

    _REL_UNWIND_CHUNK = 500

    def batch_writes(self, brain_id: str):
        """Buffer add_relationship MERGEs and UNWIND-flush on exit. Ingest time only."""

        @contextmanager
        def _batch():
            if getattr(self, "_rel_batch", None) is None:
                self._rel_batch = threading.local()
            batch = self._rel_batch
            if getattr(batch, "active", False):
                yield
                return
            batch.active = True
            batch.brain_id = brain_id
            batch.groups = {}
            try:
                yield
                self._flush_rel_batch()
            finally:
                batch.active = False
                batch.groups = None
                batch.brain_id = None

        return _batch()

    def _flush_rel_batch(self) -> int:
        batch = getattr(self, "_rel_batch", None)
        groups = getattr(batch, "groups", None) if batch is not None else None
        brain_id = getattr(batch, "brain_id", None) if batch is not None else None
        if not groups or not brain_id:
            return 0
        self.ensure_database(brain_id)
        chunk = max(1, int(self._REL_UNWIND_CHUNK))
        written = 0
        brain_a = self._shared_brain_clause("a")
        brain_b = self._shared_brain_clause("b")
        for (subj_labels, obj_labels, rel_type), rows in groups.items():
            query = f"""
            UNWIND $rows AS row
            MATCH (a:{subj_labels} {{uuid: row.subject_uuid}})
            MATCH (b:{obj_labels} {{uuid: row.object_uuid}})
            WHERE 1 = 1{brain_a}{brain_b}
            MERGE (a)-[r:{rel_type} {{uuid: row.predicate_uuid}}]->(b)
            SET r['description'] = row.description,
                r['v_id'] = row.v_id,
                r['flow_key'] = row.flow_key
            SET r += row.extra_properties
            """
            for offset in range(0, len(rows), chunk):
                slice_rows = rows[offset : offset + chunk]
                self.driver.execute_query(
                    query,
                    parameters_=self._query_params(brain_id, rows=slice_rows),
                    database_=brain_id,
                )
                written += len(slice_rows)
        return written

    def search_graph(self, nodes: list[Node], brain_id: str) -> list[Node]:
        """
        Search the graph for nodes and 1 degree relationships.
        """
        if not nodes:
            return []

        queries = []
        parameters: dict[str, Any] = {}
        if self._shared_database():
            parameters["brain_id"] = brain_id
        brain_n = self._shared_brain_clause("n")
        neighbor_where = (
            "WHERE m IS NULL OR m.brain_id = $brain_id"
            if self._shared_database()
            else ""
        )
        for index, node in enumerate(nodes):
            parameters[f"name_{index}"] = node.name
            query = f"""MATCH (n:{self._label_expression(node.labels)}) WHERE n['name'] = $name_{index}{brain_n}
    OPTIONAL MATCH (n)-[r*1]-(m)
    {neighbor_where}
    RETURN n, r, m"""
            queries.append(query)

        cypher_query = " UNION ".join(queries)
        self.ensure_database(brain_id)
        result = self.driver.execute_query(
            cypher_query, parameters_=parameters, database_=brain_id
        )
        return result

    def node_text_search(self, text: str, brain_id: str) -> list[Node]:
        """
        Search the graph for nodes by partial text match into the name of the nodes.
        """
        brain_clause = self._shared_brain_clause("n")
        cypher_query = f"""
        MATCH (n) 
        WHERE toLower(n['name']) CONTAINS toLower($text)
        {brain_clause}
        RETURN n
        """
        self.ensure_database(brain_id)
        result = self.driver.execute_query(
            cypher_query,
            parameters_=self._query_params(brain_id, text=text),
            database_=brain_id,
        )
        return [
            Node(
                uuid=node.get("uuid", "") or "",
                name=node.get("name", "") or "",
                labels=node.get("labels", []) or [],
                description=node.get("description", "") or "",
                properties=node.get("properties", {}) or {},
            )
            for node in result.records
        ]

    def get_nodes_by_uuid(
        self,
        uuids: list[str],
        brain_id: str,
        with_relationships: Optional[bool] = False,
        relationships_depth: Optional[int] = 1,
        relationships_type: Optional[list[str]] = None,
        preferred_labels: Optional[list[str]] = None,
    ) -> list[dict]:
        """
        Get nodes by their UUIDs with optional relationships.
        """
        brain_n = self._shared_brain_clause("n")
        cypher_query = f"""
        MATCH (n) WHERE n['uuid'] IN $uuids
        {brain_n}
        """
        parameters: dict[str, Any] = self._query_params(brain_id, uuids=list(uuids))

        if with_relationships:
            depth = max(int(relationships_depth or 1), 1)
            cypher_query += f"""
                OPTIONAL MATCH (n)-[r*1..{depth}]-(m)
                """
            conditions = []
            if self._shared_database():
                conditions.append("(m IS NULL OR m.brain_id = $brain_id)")
            if relationships_type and len(relationships_type) > 0:
                conditions.append(
                    "all(rel IN r WHERE type(rel) IN $relationship_types)"
                )
                parameters["relationship_types"] = list(relationships_type)
            if preferred_labels and len(preferred_labels) > 0:
                conditions.append(
                    "any(lbl IN labels(m) WHERE lbl IN $preferred_labels)"
                )
                parameters["preferred_labels"] = self._clean_labels(preferred_labels)
            if conditions:
                cypher_query += f"""
                WHERE {" AND ".join(conditions)}
                """
            cypher_query += """
            WITH n, r, m
            WHERE r IS NOT NULL OR m IS NOT NULL
            """

        cypher_query += """
        RETURN 
            n['uuid'] as uuid, n['name'] as name, labels(n) as labels, n['description'] as description, properties(n) as properties
        """

        if with_relationships:
            cypher_query += ", r, m['uuid'] as m_uuid, m['name'] as m_name, labels(m) as m_labels, m['description'] as m_description, properties(m) as m_properties"

        self.ensure_database(brain_id)
        result = self.driver.execute_query(
            cypher_query, parameters_=parameters, database_=brain_id
        )

        if with_relationships:
            return [
                {
                    "node": Node(
                        uuid=record["uuid"],
                        name=record["name"],
                        labels=record["labels"],
                        description=record["description"],
                        properties=record["properties"],
                    ),
                    "relationships": record["r"] if record["r"] else None,
                    "related_nodes": (
                        Node(
                            uuid=record["m_uuid"],
                            name=record["m_name"],
                            labels=record["m_labels"],
                            description=record["m_description"],
                            properties=record["m_properties"],
                        )
                        if record["m_uuid"]
                        else None
                    ),
                }
                for record in result.records
            ]
        else:
            return [
                Node(
                    uuid=record["uuid"],
                    name=record["name"],
                    labels=record["labels"],
                    description=record["description"],
                    properties=record["properties"],
                )
                for record in result.records
            ]

    def get_graph_entities(self, brain_id: str) -> list[str]:
        """
        Get the entities of the graph.
        """
        cypher_query = """
        MATCH (n)
        RETURN DISTINCT labels(n) as labels
        """
        self.ensure_database(brain_id)
        result = self.driver.execute_query(cypher_query, database_=brain_id)
        return [label for record in result.records for label in record["labels"]]

    def get_graph_relationships(self, brain_id: str) -> list[str]:
        """
        Get the relationships of the graph.
        """
        cypher_query = """
        CALL db.relationshipTypes() YIELD relationshipType
        RETURN relationshipType
        """
        self.ensure_database(brain_id)
        result = self.driver.execute_query(cypher_query, database_=brain_id)
        return [record["relationshipType"] for record in result.records]

    def get_by_uuid(self, uuid: str, brain_id: str) -> Node:
        """
        Retrieve a node by its UUID.

        Deprecated: use `get_by_uuids` which returns richer node data and supports batching.

        Parameters:
            uuid (str): The UUID of the node to retrieve.
            brain_id (str): Target database/brain identifier.

        Returns:
            Node or None: The matching node, or `None` if no node with the given UUID exists.
        """
        brain_clause = self._shared_brain_clause("n")
        return_clause = """
        RETURN n['uuid'] as uuid, n['name'] as name, labels(n) as labels, n['description'] as description,
        properties(n) as properties,
        n['polarity'] as polarity, n['happened_at'] as happened_at, n['last_updated'] as last_updated,
        n['observations'] as observations, n['metadata'] as metadata
        """
        typed_query = f"""
        MATCH (n:{self._node_uuid_label_union()}) WHERE n['uuid'] = $uuid
        {brain_clause}
        {return_clause}
        """
        unlabeled_query = f"""
        MATCH (n) WHERE n['uuid'] = $uuid
        {brain_clause}
        {return_clause}
        """
        self.ensure_database(brain_id)
        params = self._query_params(brain_id, uuid=uuid)
        result = self.driver.execute_query(
            typed_query,
            parameters_=params,
            database_=brain_id,
        )
        if not result.records:
            result = self.driver.execute_query(
                unlabeled_query,
                parameters_=params,
                database_=brain_id,
            )
        if not result.records or len(result.records) == 0:
            return None
        return Node(
            uuid=result.records[0].get("uuid", ""),
            name=result.records[0].get("name", "") or "",
            labels=result.records[0].get("labels", []) or [],
            description=result.records[0].get("description", "") or "",
            properties=result.records[0].get("properties", {}) or {},
        )

    def get_by_uuids(self, uuids: list[str], brain_id: str) -> list[Node]:
        """
        Retrieve nodes that match the given UUIDs from the specified database.

        Parameters:
            uuids (list[str]): Node UUIDs to fetch.
            brain_id (str): Name of the Neo4j database to query.

        Returns:
            list[Node]: Nodes with identifiers, names, labels, descriptions, and properties; includes, when available, polarity, happened_at, last_updated, observations, and metadata.
        """
        brain_clause = self._shared_brain_clause("n")
        return_clause = """
        RETURN n['uuid'] as uuid, n['name'] as name, labels(n) as labels, n['description'] as description,
        properties(n) as properties,
        n['polarity'] as polarity, n['happened_at'] as happened_at, n['last_updated'] as last_updated,
        n['observations'] as observations, n['metadata'] as metadata
        """
        typed_query = f"""
        MATCH (n:{self._node_uuid_label_union()}) WHERE n['uuid'] IN $uuids
        {brain_clause}
        {return_clause}
        """
        unlabeled_query = f"""
        MATCH (n) WHERE n['uuid'] IN $uuids
        {brain_clause}
        {return_clause}
        """
        self.ensure_database(brain_id)
        want = list(uuids)
        typed = self.driver.execute_query(
            typed_query,
            parameters_=self._query_params(brain_id, uuids=want),
            database_=brain_id,
        )
        records = list(typed.records)
        found = {record.get("uuid") for record in records if record.get("uuid")}
        missing = [uuid for uuid in want if uuid not in found]
        if missing:
            unlabeled = self.driver.execute_query(
                unlabeled_query,
                parameters_=self._query_params(brain_id, uuids=missing),
                database_=brain_id,
            )
            records.extend(unlabeled.records)
        return [
            Node(
                uuid=record.get("uuid", ""),
                name=record.get("name", ""),
                labels=record.get("labels", []),
                description=record.get("description", ""),
                properties=record.get("properties", {}),
                polarity=record.get("polarity", "neutral"),
                **(
                    {"happened_at": record.get("happened_at", None)}
                    if record.get("happened_at", None) is not None
                    else {}
                ),
                **(
                    {
                        "last_updated": record.get(
                            "last_updated", datetime.now(timezone.utc)
                        )
                    }
                    if record.get("last_updated", datetime.now(timezone.utc))
                    is not None
                    else {}
                ),
                **(
                    {"observations": record.get("observations", [])}
                    if record.get("observations", []) is not None
                    else {}
                ),
                **(
                    {"metadata": record.get("metadata", {})}
                    if record.get("metadata", {}) is not None
                    else {}
                ),
            )
            for record in records
        ]

    def get_by_identification_params(
        self,
        identification_params: IdentificationParams,
        brain_id: str,
        entity_types: Optional[list[str]] = None,
    ) -> Node:
        """
        Finds a node matching the provided identification parameters and optional entity types.

        Parameters:
            identification_params (IdentificationParams): Identification fields used to locate the node (model_dump is used to build WHERE clauses).
            brain_id (str): Target database identifier to query.
            entity_types (list[str], optional): Node labels to restrict the match; when provided, the search matches nodes with any of these labels.

        Returns:
            Node or None: The matching Node populated with uuid, name, labels, description, and properties, or `None` if no node is found.
        """

        params_dict = identification_params.model_dump(
            mode="json", exclude={"entity_types"}
        )

        where_clauses = []
        query_params = {}

        for idx, (key, value) in enumerate(params_dict.items()):
            param_name = f"param_{idx}"
            key_name = f"key_{idx}"
            where_clauses.append(f"n[${key_name}] = ${param_name}")
            query_params[key_name] = self._property_key(key)
            query_params[param_name] = value

        if self._shared_database():
            where_clauses.append("n.brain_id = $brain_id")
            query_params["brain_id"] = brain_id
        labels_str = (":" + self._label_expression(entity_types)) if entity_types else ""
        where_str = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

        cypher_query = f"""
        MATCH (n{labels_str}) {where_str}
        RETURN n['uuid'] as uuid, n['name'] as name, labels(n) as labels, n['description'] as description,
        properties(n) as properties,
        n['polarity'] as polarity, n['happened_at'] as happened_at, n['last_updated'] as last_updated,
        n['observations'] as observations, n['metadata'] as metadata
        """

        self.ensure_database(brain_id)
        result = self.driver.execute_query(
            cypher_query, parameters_=query_params, database_=brain_id
        )
        if not result.records or len(result.records) == 0:
            return None
        return Node(
            uuid=result.records[0].get("uuid", ""),
            name=result.records[0].get("name", "") or "",
            labels=result.records[0].get("labels", []) or [],
            description=result.records[0].get("description", "") or "",
            properties=result.records[0].get("properties", {}) or {},
        )

    def get_neighbors(
        self,
        nodes: list[Node | str],
        brain_id: str,
        same_type_only: bool = False,
        limit: int | None = None,
        of_types: Optional[list[str]] = None,
    ) -> Dict[str, List[Tuple[Predicate, Node]]]:
        """
        Retrieve neighboring nodes connected to each given node, grouped by source node UUID.

        Parameters:
            nodes (list[Node | str]): List of Node objects or node UUID strings to find neighbors for.
            brain_id (str): Database identifier to query.
            same_type_only (bool): If True, include only neighbors whose labels share at least one label with the source node.
            limit (int | None): Optional maximum number of neighbor records to return (applies to the entire result set).
            of_types (Optional[list[str]]): Optional list of node label names to filter neighbors by those labels.

        Returns:
            Dict[str, List[Tuple[Predicate, Node]]]: Mapping from each source node UUID to a list of tuples (Predicate, Node),
                where Predicate describes the relationship (including direction, properties, flow key, and UUID) between the source
                and the neighbor, and Node represents the neighboring node (including its UUID, name, labels, description, and properties).
        """
        if len(nodes) == 0:
            return {}

        if isinstance(nodes[0], str):
            node_uuids = nodes
        else:
            node_uuids = [node.uuid for node in nodes]

        extra = ""
        if same_type_only:
            extra += " AND size([l IN labels(n) WHERE l IN labels(c)]) > 0"
        parameters: dict[str, Any] = {"uuids": list(node_uuids)}
        if of_types:
            extra += " AND ANY(l IN labels(c) WHERE l IN $of_types)"
            parameters["of_types"] = self._clean_labels(of_types)
        if limit:
            parameters["limit"] = int(limit)
        brain_n = self._shared_brain_clause("n")
        brain_c = self._shared_brain_clause("c")
        return_clause = """
        RETURN n['uuid'] as uuid, n['name'] as name, labels(n) as labels, n['description'] as description,
        properties(n) as properties,
        n['polarity'] as polarity, n['happened_at'] as happened_at, n['last_updated'] as last_updated,
        n['observations'] as observations, n['metadata'] as metadata, r AS rel,
        CASE WHEN startNode(r) = n THEN 'out' ELSE 'in' END AS direction,
        type(r) AS rel_type, r['description'] AS rel_description, properties(r) AS rel_properties, r['flow_key'] as rel_flowkey, r['uuid'] as rel_uuid,
        c['uuid'] AS c_uuid, c['name'] AS c_name, labels(c) AS c_labels, c['description'] AS c_description, properties(c) AS c_properties
        """
        limit_clause = " LIMIT $limit" if limit else ""
        typed_query = f"""
        MATCH (n:{self._node_uuid_label_union()})
        WHERE n['uuid'] IN $uuids
        {brain_n}
        MATCH (n)-[r]-(c)
        WHERE 1 = 1{brain_c}{extra}
        {return_clause}
        {limit_clause}
        """
        unlabeled_query = f"""
        MATCH (n)-[r]-(c)
        WHERE n['uuid'] IN $uuids
        {brain_n}{brain_c}{extra}
        {return_clause}
        {limit_clause}
        """
        self.ensure_database(brain_id)
        typed = self.driver.execute_query(
            typed_query,
            parameters_=self._query_params(brain_id, **parameters),
            database_=brain_id,
        )
        records = list(typed.records)
        found = {record.get("uuid") for record in records if record.get("uuid")}
        missing = [uuid for uuid in node_uuids if uuid not in found]
        if missing:
            fallback_params = dict(parameters)
            fallback_params["uuids"] = missing
            unlabeled = self.driver.execute_query(
                unlabeled_query,
                parameters_=self._query_params(brain_id, **fallback_params),
                database_=brain_id,
            )
            records.extend(unlabeled.records)

        neighbors_dict: Dict[str, List[Tuple[Predicate, Node]]] = {
            uuid: [] for uuid in node_uuids
        }

        for record in records:
            source_uuid = record["uuid"]
            neighbor = (
                Predicate(
                    name=record.get("rel_type", "") or "",
                    description=record.get("rel_description", "") or "",
                    direction=record.get("direction", "neutral"),
                    properties=record.get("rel_properties", {}) or {},
                    flow_key=record.get("rel_flowkey", "") or "",
                    uuid=record.get("rel_uuid", "") or "",
                ),
                Node(
                    uuid=record.get("c_uuid", ""),
                    name=record.get("c_name", "") or "",
                    labels=record.get("c_labels", []) or [],
                    description=record.get("c_description", "") or "",
                    properties=record.get("c_properties", {}) or {},
                ),
            )
            if source_uuid in neighbors_dict:
                neighbors_dict[source_uuid].append(neighbor)

        return neighbors_dict

    def get_node_with_rel_by_uuid(
        self, rel_ids_with_node_ids: list[tuple[str, str]], brain_id: str
    ) -> list[dict]:
        """
        Get the node with the relationships by their UUIDs.
        """

    def get_neighbor_node_tuples(
        self, a_uuid: str, b_uuids: list[str], brain_id: str
    ) -> list[Tuple[Node, Predicate, Node]]:
        """
        Get the neighbor node tuples by their UUIDs.
        """
        cypher_query = """
        MATCH (n)-[r]-(m)
        WHERE n['uuid'] = $a_uuid AND m['uuid'] IN $b_uuids
        RETURN
            n['uuid'] as n_uuid, n['name'] as n_name, labels(n) as n_labels,
            n['description'] as n_description, properties(n) as n_properties,
            m['uuid'] as m_uuid, m['name'] as m_name, labels(m) as m_labels,
            m['description'] as m_description, properties(m) as m_properties, r as rel
        """
        self.ensure_database(brain_id)
        result = self.driver.execute_query(
            cypher_query,
            parameters_={"a_uuid": a_uuid, "b_uuids": list(b_uuids)},
            database_=brain_id,
        )

        if not result.records:
            if os.getenv("DEBUG") == "true":
                raise ValueError(
                    f"No neighbor nodes found for UUID: {a_uuid} and b_uuids: {b_uuids}"
                )
            else:
                return []

        tuples = []
        for record in result.records:
            rel = record["rel"]

            rel_type = getattr(rel, "type", None) or ""
            rel_desc = ""
            try:
                rel_desc = rel.get("description", "")
            except Exception:
                try:
                    rel_desc = rel["description"]
                except Exception:
                    rel_desc = ""

            direction = "out"
            try:
                start_node = rel.nodes[0]
                start_uuid = None
                try:
                    start_uuid = start_node.get("uuid", None)
                except Exception:
                    start_uuid = start_node["uuid"]
                if start_uuid != record["n_uuid"]:
                    direction = "in"
            except Exception:
                direction = "out"

            tuples.append(
                (
                    Node(
                        uuid=record.get("n_uuid", ""),
                        name=record.get("n_name", "") or "",
                        labels=record.get("n_labels", []) or [],
                        description=record.get("n_description", "") or "",
                        properties=record.get("n_properties", {}) or {},
                    ),
                    Predicate(
                        name=rel_type,
                        description=rel_desc,
                        direction=direction,
                    ),
                    Node(
                        uuid=record.get("m_uuid", ""),
                        name=record.get("m_name", "") or "",
                        labels=record.get("m_labels", []) or [],
                        description=record.get("m_description", "") or "",
                        properties=record.get("m_properties", {}) or {},
                    ),
                )
            )

        return tuples

    def get_connected_nodes(
        self,
        brain_id: str,
        node: Optional[Node] = None,
        uuids: Optional[list[str]] = None,
        limit: Optional[int] = 10,
        with_labels: Optional[list[str]] = None,
    ) -> list[Tuple[Node, Predicate, Node]]:
        """
        Get the connected nodes by their UUIDs.
        """
        conditions = []
        parameters: dict[str, Any] = {}
        if node:
            conditions.append("n['uuid'] = $uuid")
            parameters["uuid"] = node.uuid
        elif uuids:
            conditions.append("n['uuid'] IN $uuids")
            parameters["uuids"] = list(uuids)
        if with_labels:
            conditions.append("ANY(l IN labels(m) WHERE l IN $with_labels)")
            parameters["with_labels"] = list(with_labels)
        where_str = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        cypher_query = f"""
        MATCH (n)-[r]-(m)
        {where_str}
        RETURN
            m['uuid'] as uuid, m['name'] as name, labels(m) as labels, m['description'] as description, properties(m) as properties,
            r as rel, type(r) as rel_type, r['description'] as rel_description,
            n['uuid'] as n_uuid, n['name'] as n_name, labels(n) as n_labels, n['description'] as n_description, properties(n) as n_properties,
            CASE WHEN startNode(r) = n THEN 'out' ELSE 'in' END AS direction
        """
        self.ensure_database(brain_id)
        result = self.driver.execute_query(
            cypher_query, parameters_=parameters, database_=brain_id
        )
        return [
            (
                Node(
                    uuid=record.get("uuid", ""),
                    name=record.get("name", "") or "",
                    labels=record.get("labels", []) or [],
                    description=record.get("description", "") or "",
                    properties=record.get("properties", {}) or {},
                ),
                Predicate(
                    name=record.get("rel_type", "") or "",
                    description=record.get("rel_description", "") or "",
                    direction=record.get("direction", "neutral"),
                ),
                Node(
                    uuid=record.get("n_uuid", "") or "",
                    name=record.get("n_name", "") or "",
                    labels=record.get("n_labels", []) or [],
                    description=record.get("n_description", "") or "",
                    properties=record.get("n_properties", {}) or {},
                ),
            )
            for record in result.records
        ]

    def search_relationships(
        self,
        brain_id: str,
        limit: int = 10,
        skip: int = 0,
        relationship_types: Optional[list[str]] = None,
        from_node_labels: Optional[list[str]] = None,
        to_node_labels: Optional[list[str]] = None,
        relationship_uuids: Optional[list[str]] = None,
        query_text: Optional[str] = None,
        query_search_target: Optional[str] = "all",
    ) -> SearchRelationshipsResult:
        """
        Search the relationships of the graph.
        """
        filters = []
        parameters: dict[str, Any] = {"skip": int(skip), "limit": int(limit)}
        if relationship_types:
            filters.append("type(r) IN $relationship_types")
            parameters["relationship_types"] = list(relationship_types)
        if from_node_labels:
            filters.append("ANY(lbl IN labels(n) WHERE lbl IN $from_node_labels)")
            parameters["from_node_labels"] = self._clean_labels(from_node_labels)
        if to_node_labels:
            filters.append("ANY(lbl IN labels(m) WHERE lbl IN $to_node_labels)")
            parameters["to_node_labels"] = self._clean_labels(to_node_labels)
        if relationship_uuids:
            filters.append("r['uuid'] IN $relationship_uuids")
            parameters["relationship_uuids"] = list(relationship_uuids)
        if query_text:
            parameters["query_text"] = str(query_text)
            if query_search_target == "all":
                filters.append(
                    "(toLower(coalesce(n['name'], '')) CONTAINS toLower($query_text) OR "
                    "toLower(coalesce(m['name'], '')) CONTAINS toLower($query_text) OR "
                    "toLower(coalesce(r['description'], '')) CONTAINS toLower($query_text))"
                )
            elif query_search_target == "node_name":
                filters.append("toLower(n['name']) CONTAINS toLower($query_text)")
            elif query_search_target == "to_node_name":
                filters.append("toLower(m['name']) CONTAINS toLower($query_text)")
            elif query_search_target == "relationship_description":
                filters.append(
                    "toLower(r['description']) CONTAINS toLower($query_text)"
                )
            elif query_search_target == "relationship_name":
                filters.append("toLower(type(r)) CONTAINS toLower($query_text)")
        where_str = ("WHERE " + " AND ".join(filters)) if filters else ""
        cypher_query = f"""
        MATCH (n)-[r]->(m)
        {where_str}
        RETURN n['uuid'] AS n_uuid, n['name'] AS n_name, labels(n) AS n_labels,
            n['description'] AS n_description, properties(n) AS n_properties,
            r AS rel, type(r) AS rel_type, r['description'] AS rel_description,
            m['uuid'] AS m_uuid, m['name'] AS m_name, labels(m) AS m_labels,
            m['description'] AS m_description, properties(m) AS m_properties
        SKIP $skip
        LIMIT $limit
        """
        cypher_count = f"""
        MATCH (n)-[r]->(m)
        {where_str}
        RETURN count(r) AS total
        """
        self.ensure_database(brain_id)
        result = self.driver.execute_query(
            cypher_query, parameters_=parameters, database_=brain_id
        )
        count_result = self.driver.execute_query(
            cypher_count, parameters_=parameters, database_=brain_id
        )
        total = 0
        if count_result and count_result.records:
            total = count_result.records[0].get("total") or 0

        triples: list[Triple] = []
        for record in result.records:
            relationship = record.get("rel")
            if relationship is None:
                continue
            subject_properties = dict(record.get("n_properties") or {})
            object_properties = dict(record.get("m_properties") or {})
            relationship_properties = dict(relationship)
            subject_uuid = record.get("n_uuid") or subject_properties.get("uuid")
            object_uuid = record.get("m_uuid") or object_properties.get("uuid")
            subject_name = (
                record.get("n_name")
                or subject_properties.get("name")
                or subject_properties.get("Name")
                or subject_uuid
            )
            object_name = (
                record.get("m_name")
                or object_properties.get("name")
                or object_properties.get("Name")
                or object_uuid
            )
            subject_description = (
                record.get("n_description")
                or subject_properties.get("description")
                or subject_properties.get("Description")
            )
            object_description = (
                record.get("m_description")
                or object_properties.get("description")
                or object_properties.get("Description")
            )
            subject_labels = (
                record.get("n_labels") or subject_properties.get("labels") or []
            )
            object_labels = (
                record.get("m_labels") or object_properties.get("labels") or []
            )
            relationship_type = record.get("rel_type") or relationship.type
            relationship_description = (
                record.get("rel_description")
                or relationship_properties.get("description")
                or relationship_properties.get("Description")
            )
            subject_uuid_value = subject_uuid or str(relationship.start_node.element_id)
            object_uuid_value = object_uuid or str(relationship.end_node.element_id)
            subject_name_value = subject_name or subject_uuid_value
            object_name_value = object_name or object_uuid_value
            start_uuid = (
                relationship.start_node.get("uuid")
                if "uuid" in relationship.start_node
                else str(relationship.start_node.element_id)
            )
            direction = "out"
            if str(subject_uuid_value) != str(start_uuid):
                direction = "in"
            triples.append(
                Triple(
                    subject=Node(
                        uuid=str(subject_uuid_value),
                        name=str(subject_name_value),
                        labels=list(subject_labels),
                        description=subject_description,
                        properties=subject_properties,
                    ),
                    predicate=Predicate(
                        name=str(relationship_type),
                        description=relationship_description or "",
                        direction=direction,
                        observations=None,
                        level=None,
                        deprecated=relationship_properties.get("deprecated", False),
                    ),
                    object=Node(
                        uuid=str(object_uuid_value),
                        name=str(object_name_value),
                        labels=list(object_labels),
                        description=object_description,
                        properties=object_properties,
                    ),
                )
            )
        return SearchRelationshipsResult(results=triples, total=total)

    def search_entities(
        self,
        brain_id: str,
        limit: int = 10,
        skip: int = 0,
        node_labels: Optional[list[str]] = None,
        node_uuids: Optional[list[str]] = None,
        query_text: Optional[str] = None,
    ) -> SearchEntitiesResult:
        """
        Search the entities of the graph.
        """
        filters = []
        parameters: dict[str, Any] = {"skip": int(skip), "limit": int(limit)}
        if self._shared_database():
            filters.append("n.brain_id = $brain_id")
            parameters["brain_id"] = brain_id
        if node_labels:
            filters.append("ANY(lbl IN labels(n) WHERE lbl IN $node_labels)")
            parameters["node_labels"] = self._clean_labels(node_labels)
        if node_uuids:
            filters.append("n['uuid'] IN $node_uuids")
            parameters["node_uuids"] = list(node_uuids)
        if query_text:
            filters.append(
                "(toLower(coalesce(n['name'], '')) CONTAINS toLower($query_text))"
            )
            parameters["query_text"] = str(query_text)
        where_str = ("WHERE " + " AND ".join(filters)) if filters else ""
        cypher_query = f"""
        MATCH (n)
        {where_str}
        RETURN n['uuid'] as uuid, n['name'] as name, labels(n) as labels, n['description'] as description,
        properties(n) as properties,
        n['polarity'] as polarity, n['happened_at'] as happened_at, n['last_updated'] as last_updated,
        n['observations'] as observations, n['metadata'] as metadata
        SKIP $skip
        LIMIT $limit
        """
        cypher_count = f"""
        MATCH (n)
        {where_str}
        RETURN count(n) AS total
        """
        self.ensure_database(brain_id)
        result = self._execute_query_with_retry(
            cypher_query, brain_id, parameters=parameters
        )
        count_result = self._execute_query_with_retry(
            cypher_count, brain_id, parameters=parameters
        )
        total = 0
        if count_result and count_result.records:
            total = count_result.records[0].get("total") or 0

        nodes: list[Node] = []
        for record in result.records:
            properties_record = record.get("properties") or {}
            name = (
                record.get("name")
                or properties_record.get("name")
                or properties_record.get("Name")
                or record.get("uuid")
            )
            description = (
                record.get("description")
                or properties_record.get("description")
                or properties_record.get("Description")
            )
            uuid = record.get("uuid") or properties_record.get("uuid") or name
            labels = record.get("labels") or properties_record.get("labels") or []
            properties = dict(properties_record)
            nodes.append(
                Node(
                    uuid=str(uuid),
                    name=str(name) if name is not None else str(uuid),
                    labels=list(labels),
                    description=description,
                    properties=properties,
                )
            )
        return SearchEntitiesResult(results=nodes, total=total)

    def deprecate_relationship(
        self,
        subject: Node,
        predicate: Predicate,
        object: Node,
        brain_id: str,
    ) -> Tuple[Node, Predicate, Node] | None:
        """
        Deprecate a relationship from the graph.
        """
        cypher_query = f"""
        MATCH (a:{self._label_expression(subject.labels)}) WHERE a['name'] = $subject_name
        MATCH (b:{self._label_expression(object.labels)}) WHERE b['name'] = $object_name
        MATCH (a)-[r:{self._label_expression([predicate.name])}]->(b)
        SET r['deprecated'] = true
        RETURN a['uuid'] as a_uuid, a['name'] as a_name, labels(a) as a_labels, a['description'] as a_description, properties(a) as a_properties,
            b['uuid'] as b_uuid, b['name'] as b_name, labels(b) as b_labels, b['description'] as b_description, properties(b) as b_properties,
            r['uuid'] as r_uuid, type(r) as r_type, r['description'] as r_description, properties(r) as r_properties
        """
        self.ensure_database(brain_id)
        result = self.driver.execute_query(
            cypher_query,
            parameters_={"subject_name": subject.name, "object_name": object.name},
            database_=brain_id,
        )
        if result.records:
            return (
                Node(
                    uuid=result.records[0].get("a_uuid", "") or "",
                    name=result.records[0].get("a_name", "") or "",
                    labels=result.records[0].get("a_labels", []) or [],
                    description=result.records[0].get("a_description", "") or "",
                    properties=result.records[0].get("a_properties", {}) or {},
                ),
                Predicate(
                    name=result.records[0].get("r_type", "") or "",
                    description=result.records[0].get("r_description", "") or "",
                    direction=result.records[0].get("r_direction", "neutral"),
                ),
                Node(
                    uuid=result.records[0].get("b_uuid", "") or "",
                    name=result.records[0].get("b_name", "") or "",
                    labels=result.records[0].get("b_labels", []) or [],
                    description=result.records[0].get("b_description", "") or "",
                    properties=result.records[0].get("b_properties", {}) or {},
                ),
            )
        return None

    def update_properties(
        self,
        uuid: str,
        updating: Literal["node", "relationship"],
        brain_id: str,
        new_properties: dict,
        properties_to_remove: list[str],
    ) -> Node | Predicate | None:
        """
        Update properties on a node or relationship identified by UUID.

        Sets and/or removes properties on the matched entity and returns the updated representation.

        Parameters:
            uuid (str): UUID of the node or relationship to update.
            updating (Literal["node", "relationship"]): Whether to update a node or a relationship.
            brain_id (str): Target database identifier.
            new_properties (dict): Mapping of property keys to values to set or update on the entity.
            properties_to_remove (list[str]): List of property keys to remove from the entity.

        Returns:
            Node | Predicate | None: A `Node` when a node was updated, a `Predicate` when a relationship was updated, or `None` if no matching entity was found.
        """

        property_changes: dict[str, Any] = {}
        for property, value in (new_properties or {}).items():
            property_changes[self._property_key(property)] = self._param_value(value)
        for property in properties_to_remove or []:
            property_changes[self._property_key(property)] = None

        properties_op = "SET t += $properties" if property_changes else ""

        if updating == "node":
            brain_clause = self._shared_brain_clause("t")
            cypher_query = f"""
            MATCH (t) WHERE t['uuid'] = $uuid
            {brain_clause}
            {properties_op}
            RETURN t['uuid'] as uuid, t['name'] as name, labels(t) as labels, t['description'] as description, properties(t) as properties
            """
        elif updating == "relationship":
            brain_nm = self._shared_brain_clause("n", "m")
            cypher_query = f"""
            MATCH (n)-[t]->(m) WHERE t['uuid'] = $uuid
            {brain_nm}
            {properties_op}
            RETURN t, type(t) AS rel_type, t['description'] AS rel_description, properties(t) as properties
            """

        self.ensure_database(brain_id)
        result = self.driver.execute_query(
            cypher_query,
            parameters_=self._query_params(
                brain_id, uuid=uuid, properties=property_changes
            ),
            database_=brain_id,
        )

        if result.records:
            if updating == "node":
                return Node(
                    uuid=result.records[0].get("uuid", "") or "",
                    name=result.records[0].get("name", "") or "",
                    labels=result.records[0].get("labels", []) or [],
                    description=result.records[0].get("description", "") or "",
                    properties=result.records[0].get("properties", {}) or {},
                )
            elif updating == "relationship":
                return Predicate(
                    name=result.records[0].get("rel_type", "") or "",
                    description=result.records[0].get("rel_description", "") or "",
                    direction=result.records[0].get("direction", "neutral"),
                )
        return None

    def get_graph_relationship_types(self, brain_id: str) -> list[str]:
        """
        Return all relationship type names present in the specified brain (database).

        Parameters:
            brain_id (str): Target database name to query for relationship types.

        Returns:
            list[str]: A list of relationship type names found in the graph.
        """
        cypher_query = """
        CALL db.relationshipTypes() YIELD relationshipType
        RETURN relationshipType
        """
        self.ensure_database(brain_id)
        result = self.driver.execute_query(cypher_query, database_=brain_id)
        return [record["relationshipType"] for record in result.records]

    def get_graph_node_types(self, brain_id: str) -> list[str]:
        """
        Return the set of node label types present in the specified graph database.

        Parameters:
            brain_id (str): The target database/graph identifier to query.

        Returns:
            list[str]: A list of node label strings found in the database.
        """
        cypher_query = """
        CALL db.labels() YIELD label
        RETURN label
        """
        self.ensure_database(brain_id)
        result = self.driver.execute_query(cypher_query, database_=brain_id)
        return [record["label"] for record in result.records]

    def get_graph_node_properties(self, brain_id: str) -> list[str]:
        """
        Return all distinct node property keys present in the database, ordered alphabetically.

        Returns:
            properties (list[str]): Sorted list of distinct property key names used on nodes.
        """
        cypher_query = """
        MATCH (n)
        UNWIND keys(n) AS property
        RETURN DISTINCT property
        ORDER BY property
        """
        self.ensure_database(brain_id)
        result = self.driver.execute_query(cypher_query, database_=brain_id)
        return [record["property"] for record in result.records]

    @staticmethod
    def _escape_cypher_name(name: str) -> str:
        return "`" + str(name).replace("`", "``") + "`"

    def get_graph_summary(self, brain_id: str) -> GraphSummary:
        """
        Count nodes, relationships, nodes per label and relationships per type.

        Every count is a single-label or single-type pattern, which Neo4j answers
        from its count store instead of scanning the graph.

        Parameters:
            brain_id (str): Target database name to summarize.

        Returns:
            GraphSummary: Totals plus per-label and per-type counts.
        """
        self.ensure_database(brain_id)
        tokens_result = self.driver.execute_query(
            """
            CALL db.labels() YIELD label
            RETURN 'label' AS kind, label AS name
            UNION ALL
            CALL db.relationshipTypes() YIELD relationshipType
            RETURN 'type' AS kind, relationshipType AS name
            """,
            database_=brain_id,
        )
        labels: list[str] = []
        rel_types: list[str] = []
        for record in tokens_result.records:
            name = record.get("name")
            if not name:
                continue
            if record.get("kind") == "label":
                labels.append(name)
            else:
                rel_types.append(name)

        shared = self._shared_database()
        parameters: dict[str, str] = {}
        if shared:
            parameters["brain_id"] = brain_id
            node_match = "(n {brain_id: $brain_id})"
            rel_match = "(n {brain_id: $brain_id})-[r]->()"
            label_match = (
                "(n:{label} {{brain_id: $brain_id}})"
            )
            type_match = (
                "(n {{brain_id: $brain_id}})-[r:{rel}]->()"
            )
        else:
            node_match = "(n)"
            rel_match = "()-[r]->()"
            label_match = "(n:{label})"
            type_match = "()-[r:{rel}]->()"
        parts = [
            f"MATCH {node_match} WITH count(n) AS count "
            "RETURN 'nodes' AS kind, '' AS name, count",
            f"MATCH {rel_match} WITH count(r) AS count "
            "RETURN 'relationships' AS kind, '' AS name, count",
        ]
        for index, label in enumerate(labels):
            parameters[f"label_{index}"] = label
            escaped = self._escape_cypher_name(label)
            pattern = label_match.format(label=escaped)
            parts.append(
                f"MATCH {pattern} WITH count(n) AS count "
                f"RETURN 'label' AS kind, $label_{index} AS name, count"
            )
        for index, rel_type in enumerate(rel_types):
            parameters[f"type_{index}"] = rel_type
            escaped = self._escape_cypher_name(rel_type)
            pattern = type_match.format(rel=escaped)
            parts.append(
                f"MATCH {pattern} WITH count(r) AS count "
                f"RETURN 'type' AS kind, $type_{index} AS name, count"
            )
        counts_result = self.driver.execute_query(
            "\nUNION ALL\n".join(parts),
            parameters_=parameters,
            database_=brain_id,
        )
        nodes = 0
        relationships = 0
        label_counts: dict[str, int] = {}
        rel_type_counts: dict[str, int] = {}
        for record in counts_result.records:
            kind = record.get("kind")
            count = int(record.get("count") or 0)
            if kind == "nodes":
                nodes = count
            elif kind == "relationships":
                relationships = count
            elif kind == "label":
                label_counts[record.get("name")] = count
            elif kind == "type":
                rel_type_counts[record.get("name")] = count
        return GraphSummary.from_counts(
            nodes, relationships, label_counts, rel_type_counts
        )

    def update_node(
        self,
        uuid: str,
        brain_id: str,
        new_name: Optional[str] = None,
        new_description: Optional[str] = None,
        new_labels: Optional[list[str]] = None,
        new_properties: Optional[dict] = None,
        properties_to_remove: Optional[list[str]] = None,
    ) -> Node | None:
        """
        Update the node identified by `uuid` with the provided name, description, labels, and property changes.

        If `new_properties` is provided, only properties that are new or whose values differ from the existing node are set; existing properties not mentioned are left unchanged. If `properties_to_remove` is provided, those properties are removed. If `new_labels` is provided, existing labels are removed (if the node was loaded) and replaced with the cleaned `new_labels`. If no changes are specified, the function returns the existing node (or None if not found) without executing an update.

        Parameters:
            uuid (str): UUID of the node to update.
            brain_id (str): Target database/brain identifier.
            new_name (Optional[str]): New value for the node's `name` property.
            new_description (Optional[str]): New value for the node's `description` property.
            new_labels (Optional[list[str]]): New labels to assign to the node; labels will be cleaned and applied.
            new_properties (Optional[dict]): Properties to add or update; only keys that are new or changed are applied when the existing node can be loaded.
            properties_to_remove (Optional[list[str]]): Property keys to remove from the node.

        Returns:
            Node or None: The updated Node when the update succeeds, the existing Node if no changes were requested, or `None` if the node does not exist or no update occurred.
        """
        property_changes: dict[str, Any] = {}

        existing_node = None
        if new_properties:
            existing_node = self.get_by_uuid(uuid, brain_id)
            if not existing_node:
                return None

        if new_name:
            property_changes["name"] = self._param_value(new_name)

        if new_description:
            property_changes["description"] = self._param_value(new_description)

        if new_properties and existing_node:
            existing_properties = existing_node.properties or {}

            for property_key, new_value in new_properties.items():
                existing_value = existing_properties.get(property_key)

                if (
                    property_key not in existing_properties
                    or existing_value != new_value
                ):
                    key_str = self._clean_property_key(property_key)
                    property_changes[key_str] = self._param_value(new_value)
        elif new_properties:
            for property_key, value in new_properties.items():
                key_str = self._clean_property_key(property_key)
                property_changes[key_str] = self._param_value(value)

        for prop in properties_to_remove or []:
            property_changes[self._clean_property_key(prop)] = None

        set_clause = "SET n += $properties" if property_changes else ""

        labels_clause = ""
        if new_labels:
            new_labels_expression = self._label_expression(new_labels)
            node_for_labels = existing_node
            if not node_for_labels:
                node_for_labels = self.get_by_uuid(uuid, brain_id)
            if node_for_labels:
                current_labels = [
                    label
                    for label in self._clean_labels(node_for_labels.labels or [])
                    if label
                ]
                if current_labels:
                    labels_clause = (
                        f"REMOVE n:{self._label_expression(current_labels)}\n"
                    )
            labels_clause += f"SET n:{new_labels_expression}"

        if not set_clause and not labels_clause:
            return existing_node if existing_node else self.get_by_uuid(uuid, brain_id)

        brain_clause = self._shared_brain_clause("n")
        return_clause = """
        RETURN n['uuid'] as uuid, n['name'] as name, labels(n) as labels,
            n['description'] as description, properties(n) as properties
        """
        typed_query = f"""
        MATCH (n:{self._node_uuid_label_union()})
        WHERE n['uuid'] = $uuid
        {brain_clause}
        {set_clause}
        {labels_clause}
        {return_clause}
        """
        unlabeled_query = f"""
        MATCH (n)
        WHERE n['uuid'] = $uuid
        {brain_clause}
        {set_clause}
        {labels_clause}
        {return_clause}
        """

        self.ensure_database(brain_id)
        params = self._query_params(brain_id, uuid=uuid, properties=property_changes)
        result = self.driver.execute_query(
            typed_query,
            parameters_=params,
            database_=brain_id,
        )
        if not result.records:
            result = self.driver.execute_query(
                unlabeled_query,
                parameters_=params,
                database_=brain_id,
            )

        if result.records:
            return Node(
                uuid=result.records[0].get("uuid", "") or "",
                name=result.records[0].get("name", "") or "",
                labels=result.records[0].get("labels", []) or [],
                description=result.records[0].get("description", "") or "",
                properties=result.records[0].get("properties", {}) or {},
            )

        return None

    def get_schema(self, brain_id: str) -> dict:
        """
        Retrieve the graph schema for the given brain, including node labels, relationship types, and event names.

        Parameters:
            brain_id (str): Identifier of the Neo4j database/brain to query.

        Returns:
            dict: A dictionary with keys:
                - "labels": list of node label names (str).
                - "relationships": list of relationship type names (str).
                - "event_names": list of node names (str) for nodes labeled "EVENT".
        """
        self.ensure_database(brain_id)

        labels_query = "CALL db.labels() YIELD label RETURN label"
        relationships_query = (
            "CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType"
        )
        event_names_query = "MATCH (n) WHERE 'EVENT' IN labels(n) RETURN n.name as name"

        labels_result = self.driver.execute_query(labels_query, database_=brain_id)
        relationships_result = self.driver.execute_query(
            relationships_query, database_=brain_id
        )
        event_names_result = self.driver.execute_query(
            event_names_query, database_=brain_id
        )

        labels = [record["label"] for record in labels_result.records]
        relationships = [
            record["relationshipType"] for record in relationships_result.records
        ]
        event_names = [record["name"] for record in event_names_result.records]

        return {
            "labels": labels,
            "relationships": relationships,
            "event_names": event_names,
        }

    def get_2nd_degree_hops(
        self,
        from_: List[str],
        flattened: bool,
        vector_store_adapter: VectorStoreClient,
        brain_id: str,
    ) -> Dict[str, List[Tuple[Predicate, Node, List[Tuple[Predicate, Node]]]]]:
        """
        Retrieve second-degree neighbor nodes from the given starting nodes.

        Parameters:
            from_ (List[str]): List of node UUIDs to start the hop from.
            flattened (bool): Whether to flatten the result structure.
            vector_store_adapter (VectorStoreClient): Adapter to the vector store.
            brain_id (str): Identifier of the brain or graph context.

        Returns:
            Dict[str, List[Tuple[Predicate, Node, List[Tuple[Predicate, Node]]]]]: Mapping from each starting node UUID to a list of tuples containing
                a predicate to a neighbor node, the neighbor node itself, and a list of tuples for that neighbor's predicates and their connected nodes.
        """
        return super().get_2nd_degree_hops(
            from_, flattened, vector_store_adapter, brain_id
        )

    def check_node_existence(
        self,
        uuid: str,
        name: str,
        labels: list[str],
        brain_id: str,
    ) -> bool:
        """
        Determine whether a node with the given UUID, name, and labels exists in the specified database.

        Parameters:
            uuid (str): Node identifier to match.
            name (str): Node name to match.
            labels (list[str]): All labels the node must have.
            brain_id (str): Target database name.

        Returns:
            bool: True if a node matching the UUID, name, and labels exists, False otherwise.
        """
        brain_clause = "AND n.brain_id = $brain_id" if self._shared_database() else ""
        cypher_query = f"""
        MATCH (n:{self._label_expression(labels)})
        WHERE n['name'] = $name
        AND n['uuid'] = $uuid
        {brain_clause}
        RETURN n
        """
        self.ensure_database(brain_id)
        parameters = {"uuid": uuid, "name": name}
        if self._shared_database():
            parameters["brain_id"] = brain_id
        result = self.driver.execute_query(
            cypher_query, parameters_=parameters, database_=brain_id
        )
        return len(result.records) > 0

    def get_neighborhood(
        self, node: Node | str, depth: int, brain_id: str
    ) -> list[dict]:
        """
        Retrieve the neighborhood of a node up to a specified depth as a nested structure.

        Parameters:
            node (Node | str): The starting node or its UUID.
            depth (int): Maximum number of hops to traverse; must be >= 1.
            brain_id (str): Identifier for the brain/graph to scope the query.

        Returns:
            list[dict]: A list of neighbor dictionaries. Each dictionary contains the keys
            `node` (the neighboring Node), `predicate` (the connecting Predicate),
            `direction` (relationship direction relative to the starting node), and
            `neighbors` (a list of child neighbor dictionaries with the same shape).
        """
        if depth < 1:
            return []
        node_uuid = node.uuid if isinstance(node, Node) else node
        return self._get_neighborhood_recursive(node_uuid, depth, brain_id, set())

    def _get_neighborhood_recursive(
        self, node_uuid: str, depth: int, brain_id: str, path_visited: set[str]
    ) -> list[dict]:
        """
        Recursively collects neighboring nodes and their connecting predicates up to the specified depth.

        Parameters:
            node_uuid (str): UUID of the node to start traversal from.
            depth (int): Maximum number of hops to traverse; values less than 1 result in no neighbors.
            brain_id (str): Database/brain identifier to run the query against.
            path_visited (set[str]): Set of node UUIDs already visited in the current traversal path; used to prevent cycles.

        Returns:
            list[dict]: A list of neighbor entries. Each entry is a dict with keys:
                - "predicate": a Predicate instance describing the relationship from the current node to the neighbor.
                - "node": a Node instance representing the neighboring node.
                - "neighbors": a list of nested neighbor entries (same structure) for further hops.
        """
        if depth < 1 or node_uuid in path_visited:
            return []

        path_visited = path_visited.copy()
        path_visited.add(node_uuid)

        brain_clause = self._shared_brain_clause("n", "m")
        cypher_query = f"""
        MATCH (n)-[r]-(m)
        WHERE n['uuid'] = $uuid
        {brain_clause}
        RETURN 
            r as rel,
            type(r) as rel_type,
            r['description'] as rel_description,
            properties(r) as rel_properties,
            r['flow_key'] as rel_flowkey,
            r['uuid'] as rel_uuid,
            r['last_updated'] as rel_last_updated,
            r['observations'] as rel_observations,
            r['amount'] as rel_amount,
            CASE WHEN startNode(r) = n THEN 'out' ELSE 'in' END AS direction,
            m['uuid'] as m_uuid,
            m['name'] as m_name,
            labels(m) as m_labels,
            m['description'] as m_description,
            properties(m) as m_properties,
            m['polarity'] as m_polarity,
            m['metadata'] as m_metadata,
            m['happened_at'] as m_happened_at,
            m['last_updated'] as m_last_updated,
            m['observations'] as m_observations
        """

        self.ensure_database(brain_id)
        result = self.driver.execute_query(
            cypher_query,
            parameters_=self._query_params(brain_id, uuid=node_uuid),
            database_=brain_id,
        )

        neighbors = []
        for record in result.records:
            neighbor_node_uuid = record.get("m_uuid", "")
            if neighbor_node_uuid in path_visited:
                continue

            neighbor_node = Node(
                uuid=neighbor_node_uuid,
                name=record.get("m_name", "") or "",
                labels=record.get("m_labels", []) or [],
                description=record.get("m_description", "") or "",
                properties=always_dict(record.get("m_properties", {})),
                polarity=record.get("m_polarity", "neutral"),
                metadata=always_dict(record.get("m_metadata", {})),
                happened_at=record.get("m_happened_at", "") or "",
                last_updated=record.get("m_last_updated", "") or "",
                observations=record.get("m_observations", []) or [],
            )

            predicate = Predicate(
                name=record.get("rel_type", "") or "",
                description=record.get("rel_description", "") or "",
                direction=record.get("direction", "neutral"),
                properties=always_dict(record.get("rel_properties", {})),
                flow_key=record.get("rel_flowkey", "") or "",
                uuid=record.get("rel_uuid", "") or "",
                last_updated=record.get("rel_last_updated", "") or "",
                observations=record.get("rel_observations", []) or [],
                amount=record.get("rel_amount"),
            )

            nested_neighbors = self._get_neighborhood_recursive(
                neighbor_node_uuid, depth - 1, brain_id, path_visited
            )

            neighbors.append(
                {
                    "predicate": predicate,
                    "node": neighbor_node,
                    "neighbors": nested_neighbors,
                }
            )

        return neighbors

    def get_event_centric_neighbors(
        self,
        nodes: list[Node | str],
        brain_id: str,
    ) -> List[Tuple[Node, Predicate, Node, Predicate, Node]]:
        """
        Retrieve the event-centric neighbors of a node.
        """
        if len(nodes) == 0:
            return []
        if isinstance(nodes[0], str):
            node_uuids = nodes
        else:
            node_uuids = [node.uuid for node in nodes]
        brain_seed = (
            "AND n.brain_id = $brain_id AND m.brain_id = $brain_id"
            if self._shared_database()
            else ""
        )
        brain_event = (
            "AND m.brain_id = $brain_id AND n.brain_id = $brain_id"
            if self._shared_database()
            else ""
        )
        brain_other = (
            "AND (b IS NULL OR b.brain_id = $brain_id)"
            if self._shared_database()
            else ""
        )
        fact_return = """
            n['uuid'] as n_uuid, n['name'] as n_name, labels(n) as n_labels, n['description'] as n_description, properties(n) as n_properties, n['polarity'] as n_polarity, n['metadata'] as n_metadata, n['happened_at'] as n_happened_at, n['last_updated'] as n_last_updated, n['observations'] as n_observations,
            r['uuid'] as r_uuid, type(r) as r_type, r['description'] as r_description, properties(r) as r_properties, r['flow_key'] as r_flow_key, r['last_updated'] as r_last_updated, r['observations'] as r_observations, r['amount'] as r_amount,
            CASE WHEN startNode(r) = n THEN 'out' ELSE 'in' END AS r_direction,
            m['uuid'] as m_uuid, m['name'] as m_name, labels(m) as m_labels, m['description'] as m_description, properties(m) as m_properties, m['polarity'] as m_polarity, m['metadata'] as m_metadata, m['happened_at'] as m_happened_at, m['last_updated'] as m_last_updated, m['observations'] as m_observations,
            r2['uuid'] as r2_uuid, type(r2) as r2_type, r2['description'] as r2_description, properties(r2) as r2_properties, r2['flow_key'] as r2_flow_key, r2['last_updated'] as r2_last_updated, r2['observations'] as r2_observations, r2['amount'] as r2_amount,
            CASE WHEN r2 IS NULL THEN 'neutral' WHEN startNode(r2) = m THEN 'out' ELSE 'in' END AS r2_direction,
            b['uuid'] as b_uuid, b['name'] as b_name, labels(b) as b_labels, b['description'] as b_description, properties(b) as b_properties, b['polarity'] as b_polarity, b['metadata'] as b_metadata, b['happened_at'] as b_happened_at, b['last_updated'] as b_last_updated, b['observations'] as b_observations
        """
        cypher_query = f"""
        MATCH (n)-[r]-(m)
        WHERE n['uuid'] IN $node_uuids
        AND type(r) <> 'HUB_BRIDGE'
        AND 'EVENT' IN labels(m)
        {brain_seed}
        OPTIONAL MATCH (m)-[r2]-(b)
        WHERE r2['flow_key'] = r['flow_key']
        AND type(r2) <> 'HUB_BRIDGE'
        AND b['uuid'] <> n['uuid']
        {brain_other}
        RETURN {fact_return}
        UNION
        MATCH (m)-[r]-(n)
        WHERE m['uuid'] IN $node_uuids
        AND type(r) <> 'HUB_BRIDGE'
        AND 'EVENT' IN labels(m)
        {brain_event}
        OPTIONAL MATCH (m)-[r2]-(b)
        WHERE r2['flow_key'] = r['flow_key']
        AND type(r2) <> 'HUB_BRIDGE'
        AND b['uuid'] <> n['uuid']
        {brain_other}
        RETURN {fact_return}
        """
        self.ensure_database(brain_id)
        parameters: dict[str, Any] = {"node_uuids": list(node_uuids)}
        if self._shared_database():
            parameters["brain_id"] = brain_id
        result = self.driver.execute_query(
            cypher_query,
            parameters_=parameters,
            database_=brain_id,
        )
        return [
            (
                Node(
                    uuid=record.get("n_uuid", "") or "",
                    name=record.get("n_name", "") or "",
                    labels=record.get("n_labels", []) or [],
                    description=record.get("n_description", "") or "",
                    properties=always_dict(record.get("n_properties", {})),
                    polarity=record.get("n_polarity", "neutral"),
                    metadata=always_dict(record.get("n_metadata", {})),
                    happened_at=record.get("n_happened_at", "") or "",
                    last_updated=record.get("n_last_updated", "") or "",
                    observations=record.get("n_observations", []) or [],
                ),
                Predicate(
                    uuid=record.get("r_uuid", "") or "",
                    name=record.get("r_type", "") or "",
                    description=record.get("r_description", "") or "",
                    direction=record.get("r_direction", "neutral"),
                    properties=always_dict(record.get("r_properties", {})),
                    flow_key=record.get("r_flow_key", "") or "",
                    last_updated=record.get("r_last_updated", "") or "",
                    observations=record.get("r_observations", []) or [],
                    amount=record.get("r_amount"),
                ),
                Node(
                    uuid=record.get("m_uuid", "") or "",
                    name=record.get("m_name", "") or "",
                    labels=record.get("m_labels", []) or [],
                    description=record.get("m_description", "") or "",
                    properties=always_dict(record.get("m_properties", {})),
                    polarity=record.get("m_polarity", "neutral"),
                    metadata=always_dict(record.get("m_metadata", {})),
                    happened_at=record.get("m_happened_at", "") or "",
                    last_updated=record.get("m_last_updated", "") or "",
                    observations=record.get("m_observations", []) or [],
                ),
                Predicate(
                    uuid=record.get("r2_uuid", "") or "",
                    name=record.get("r2_type", "") or "",
                    description=record.get("r2_description", "") or "",
                    direction=record.get("r2_direction") or "neutral",
                    properties=always_dict(record.get("r2_properties", {})),
                    flow_key=record.get("r2_flow_key", "") or "",
                    last_updated=record.get("r2_last_updated") or datetime.now(timezone.utc),
                    observations=record.get("r2_observations", []) or [],
                    amount=record.get("r2_amount"),
                ),
                Node(
                    uuid=record.get("b_uuid", "") or "",
                    name=record.get("b_name", "") or "",
                    labels=record.get("b_labels", []) or [],
                    description=record.get("b_description", "") or "",
                    properties=always_dict(record.get("b_properties", {})),
                    polarity=record.get("b_polarity") or "neutral",
                    metadata=always_dict(record.get("b_metadata", {})),
                    happened_at=record.get("b_happened_at", "") or "",
                    last_updated=record.get("b_last_updated") or datetime.now(timezone.utc),
                    observations=record.get("b_observations", []) or [],
                ),
            )
            for record in result.records
        ]

    def get_nexts_by_flow_key(
        self, predicates: list[PredicateWithFlowKey], brain_id: str
    ) -> List[Tuple[Node, Predicate, Node]]:
        """
        Retrieve the next connected node tuple(s) for a relationship identified by a flow key, grouped by the predicate UUID.

        Parameters:
            predicates (list[PredicateWithFlowKey]): A list of predicates with their flow keys.
            brain_id (str): Database name (brain) to execute the query against.

        Returns:
            Dict[str, List[Tuple[Node, Predicate, Node]]]: A dictionary mapping predicate UUIDs to lists of (subject node, predicate, object node) tuples that are the next nodes matching the provided flow key; empty dictionary if none are found for any predicate UUID.
        """
        res = {}
        for predicate in predicates:
            cypher_query = f"""
            MATCH ()-[r]-(m)-[r2]-(b)
            WHERE r['uuid'] = $predicate_uuid
            AND r2['flow_key'] = $flow_key
            RETURN
                m['uuid'] as m_uuid, m['name'] as m_name, labels(m) as m_labels, m['description'] as m_description, properties(m) as m_properties, m['polarity'] as m_polarity, m['metadata'] as m_metadata, m['happened_at'] as m_happened_at, m['last_updated'] as m_last_updated, m['observations'] as m_observations,
                r2['uuid'] as r2_uuid, type(r2) as r2_type, r2['description'] as r2_description, properties(r2) as r2_properties, r2['flow_key'] as r2_flow_key, r2['last_updated'] as r2_last_updated, r2['observations'] as r2_observations, r2['amount'] as r2_amount,
                CASE WHEN startNode(r2) = m THEN 'out' ELSE 'in' END AS r2_direction,
                b['uuid'] as b_uuid, b['name'] as b_name, labels(b) as b_labels, b['description'] as b_description, properties(b) as b_properties, b['polarity'] as b_polarity, b['metadata'] as b_metadata, b['happened_at'] as b_happened_at, b['last_updated'] as b_last_updated, b['observations'] as b_observations
            """
            self.ensure_database(brain_id)
            result = self.driver.execute_query(
                cypher_query,
                parameters_={
                    "predicate_uuid": predicate["predicate_uuid"],
                    "flow_key": predicate["flow_key"],
                },
                database_=brain_id,
            )
            res[predicate["predicate_uuid"]] = [
                (
                    Node(
                        uuid=record.get("m_uuid", "") or "",
                        name=record.get("m_name", "") or "",
                        labels=record.get("m_labels", []) or [],
                        description=record.get("m_description", "") or "",
                        properties=always_dict(record.get("m_properties", {})),
                        polarity=record.get("m_polarity", "neutral"),
                        metadata=always_dict(record.get("m_metadata", {})),
                        happened_at=record.get("m_happened_at", "") or "",
                        last_updated=record.get("m_last_updated", "") or "",
                        observations=record.get("m_observations", []) or [],
                    ),
                    Predicate(
                        uuid=record.get("r2_uuid", "") or "",
                        name=record.get("r2_type", "") or "",
                        description=record.get("r2_description", "") or "",
                        direction=record.get("r2_direction", "neutral"),
                        properties=always_dict(record.get("r2_properties", {})),
                        flow_key=record.get("r2_flow_key", "") or "",
                        last_updated=record.get("r2_last_updated", "") or "",
                        observations=record.get("r2_observations", []) or [],
                        amount=record.get("r2_amount"),
                    ),
                    Node(
                        uuid=record.get("b_uuid", "") or "",
                        name=record.get("b_name", "") or "",
                        labels=record.get("b_labels", []) or [],
                        description=record.get("b_description", "") or "",
                        properties=always_dict(record.get("b_properties", {})),
                        polarity=record.get("b_polarity", "neutral"),
                        metadata=always_dict(record.get("b_metadata", {})),
                        happened_at=record.get("b_happened_at", "") or "",
                        last_updated=record.get("b_last_updated", "") or "",
                        observations=record.get("b_observations", []) or [],
                    ),
                )
                for record in result.records
            ]
        return res

    _NODE_UUID_LOOKUP_LABELS = (
        "EVENT",
        "PERSON",
        "CONCEPT",
        "INSTRUCTION",
        "DATE",
        "LOCATION",
        "ORGANIZATION",
        "USER",
        "PRODUCT",
        "TOOL",
        "ACTOR",
        "ENTITY",
        "PLACE",
        "TIME",
        "DOCUMENT",
        "SESSION",
        "TOPIC",
        "FEATURE",
        "PROJECT",
        "ITEM",
        "OBJECT",
        "PHRASE",
        "PREFERENCE",
        "ACTIVITY",
        "BENEFIT",
        "ACTION",
        "TECHNIQUE",
        "RESOURCE",
        "SKILL",
        "LANGUAGE",
        "APPLICATION",
        "MATERIAL",
        "TIP",
        "PLATFORM",
        "GOAL",
        "PODCAST",
        "INGREDIENT",
        "APP",
        "STRATEGY",
        "FOOD",
    )

    _REL_UUID_LOOKUP_TYPES = (
        "MADE",
        "INITIATED",
        "PERFORMED",
        "EXPERIENCED",
        "COVERED",
        "TARGETED",
        "AFFECTED",
        "RESULTED",
        "OCCURRED",
        "WITHIN",
        "OCCURRED_WITHIN",
        "HUB_BRIDGE",
        "USES",
        "SUGGESTED",
    )

    def _node_uuid_label_union(self) -> str:
        return "|".join(
            self._escape_identifier(name) for name in self._NODE_UUID_LOOKUP_LABELS
        )

    def _rel_uuid_type_union(self, extra: list[str] | None = None) -> str:
        names: list[str] = list(self._REL_UUID_LOOKUP_TYPES)
        if extra:
            names.extend(self._clean_labels(extra))
        seen: list[str] = []
        for name in names:
            if name and name not in seen:
                seen.append(name)
        return "|".join(self._escape_identifier(name) for name in seen)

    def _triples_from_rel_records(self, records) -> List[Tuple[Node, Predicate, Node]]:
        return [
            (
                Node(
                    uuid=record.get("n_uuid", "") or "",
                    name=record.get("n_name", "") or "",
                    labels=record.get("n_labels", []) or [],
                    description=record.get("n_description", "") or "",
                    properties=record.get("n_properties", {}) or {},
                ),
                Predicate(
                    name=record.get("r_type", "") or "",
                    description=record.get("r_description", "") or "",
                    direction=record.get("r_direction", "neutral"),
                    properties=record.get("r_properties", {}) or {},
                ),
                Node(
                    uuid=record.get("m_uuid", "") or "",
                    name=record.get("m_name", "") or "",
                    labels=record.get("m_labels", []) or [],
                    description=record.get("m_description", "") or "",
                    properties=record.get("m_properties", {}) or {},
                ),
            )
            for record in records
        ]

    def get_triples_by_uuid(
        self,
        uuids: list[str],
        brain_id: str,
        rel_types: list[str] | None = None,
    ) -> List[Tuple[Node, Predicate, Node]]:
        want = [uuid for uuid in uuids or [] if uuid]
        if not want:
            return []
        brain_nm = self._shared_brain_clause("n", "m")
        return_clause = """
            n['uuid'] as n_uuid, n['name'] as n_name, labels(n) as n_labels, n['description'] as n_description, properties(n) as n_properties,
            r['uuid'] as r_uuid, type(r) as r_type, r['description'] as r_description, properties(r) as r_properties,
            m['uuid'] as m_uuid, m['name'] as m_name, labels(m) as m_labels, m['description'] as m_description, properties(m) as m_properties
        """
        typed_query = f"""
        MATCH (n)-[r:{self._rel_uuid_type_union(rel_types)}]-(m) WHERE r['uuid'] IN $uuids
        {brain_nm}
        RETURN {return_clause}
        """
        self.ensure_database(brain_id)
        typed = self.driver.execute_query(
            typed_query,
            parameters_=self._query_params(brain_id, uuids=list(want)),
            database_=brain_id,
        )
        triples = self._triples_from_rel_records(typed.records)
        found = {
            record.get("r_uuid") for record in typed.records if record.get("r_uuid")
        }
        missing = [uuid for uuid in want if uuid not in found]
        if not missing:
            return triples
        unlabeled_query = f"""
        MATCH (n)-[r]-(m) WHERE r['uuid'] IN $uuids
        {brain_nm}
        RETURN {return_clause}
        """
        unlabeled = self.driver.execute_query(
            unlabeled_query,
            parameters_=self._query_params(brain_id, uuids=list(missing)),
            database_=brain_id,
        )
        triples.extend(self._triples_from_rel_records(unlabeled.records))
        return triples

    def nodes_and_edges_citing(self, brain_id: str, chunk_ids: list[str], edge_uuids: list[str]):
        self.ensure_database(brain_id)
        wanted = [str(item) for item in chunk_ids if item]
        known = [str(item) for item in edge_uuids if item]
        brain_clause = self._shared_brain_clause("n")
        node_rows = self.driver.execute_query(
            f"""
            MATCH (n)
            WHERE any(cid IN coalesce(n.source_chunk_ids, []) WHERE cid IN $chunk_ids)
            {brain_clause}
            RETURN n['uuid'] AS uuid, n['name'] AS name, labels(n) AS labels,
                   n['description'] AS description, properties(n) AS properties
            """,
            parameters_=self._query_params(brain_id, chunk_ids=wanted),
            database_=brain_id,
        )
        nodes = [
            Node(
                uuid=str(record.get("uuid") or ""),
                name=str(record.get("name") or ""),
                labels=list(record.get("labels") or []),
                description=record.get("description") or "",
                properties=record.get("properties") or {},
            )
            for record in node_rows.records
            if record.get("uuid")
        ]
        edge_clause = self._shared_brain_clause("a", "b")
        edge_rows = self.driver.execute_query(
            f"""
            MATCH (a)-[r]->(b)
            WHERE r.uuid IN $edge_uuids
               OR any(cid IN coalesce(r.source_chunk_ids, []) WHERE cid IN $chunk_ids)
               OR any(cid IN coalesce(r.properties.source_chunk_ids, []) WHERE cid IN $chunk_ids)
            {edge_clause}
            RETURN a['uuid'] AS tail, b['uuid'] AS tip, type(r) AS rel_type,
                   r['description'] AS description, properties(r) AS properties
            """,
            parameters_=self._query_params(brain_id, chunk_ids=wanted, edge_uuids=known),
            database_=brain_id,
        )
        triples = []
        for record in edge_rows.records:
            properties = record.get("properties") or {}
            rel_uuid = str(properties.get("uuid") or "")
            triples.append(
                (
                    Node(uuid=str(record.get("tail") or ""), name="", labels=[], properties={}),
                    Predicate(
                        uuid=rel_uuid,
                        name=str(record.get("rel_type") or ""),
                        description=str(record.get("description") or ""),
                        properties=properties,
                    ),
                    Node(uuid=str(record.get("tip") or ""), name="", labels=[], properties={}),
                )
            )
        return nodes, triples

    def remove_nodes(self, uuids: list[str], brain_id: str) -> list[Node]:
        """
        Remove nodes from the graph.
        """
        cypher_query = """
        MATCH (n) WHERE n['uuid'] IN $uuids
        WITH n, {
        uuid: n['uuid'],
        name: n['name'],
        labels: labels(n),
        description: n['description'],
        properties: properties(n),
        polarity: n['polarity'],
        metadata: n['metadata'],
        happened_at: n['happened_at'],
        last_updated: n['last_updated'],
        observations: n['observations']
        } AS node
        DELETE n
        RETURN node
        """
        self.ensure_database(brain_id)
        result = self.driver.execute_query(
            cypher_query,
            parameters_={"uuids": list(uuids)},
            database_=brain_id,
        )
        return [Node(**record.get("node", {})) for record in result.records]

    def remove_relationships(
        self,
        relationships: list[Tuple[NodeDict, PredicateDict, NodeDict]],
        brain_id: str,
    ) -> list[Tuple[Node, Predicate, Node]]:
        """
        Remove relationships from the graph. Matches each relationship either by
        predicate uuid (r.uuid) or by tip/tail node identifiers (node uuid or
        name + labels). Returns the list of deleted triples (tail, predicate, head).
        """
        self.ensure_database(brain_id)
        deleted: list[Tuple[Node, Predicate, Node]] = []
        by_rel_uuid: list[str] = []
        by_tip_tail: list[Tuple[NodeDict, PredicateDict, NodeDict]] = []
        for tail, pred, head in relationships:
            if pred.get("uuid"):
                by_rel_uuid.append(pred["uuid"])
            else:
                by_tip_tail.append((tail, pred, head))
        with_fields = """
            n['uuid'] AS n_uuid, n['name'] AS n_name, labels(n) AS n_labels, n['description'] AS n_description, properties(n) AS n_properties,
            r['uuid'] AS r_uuid, type(r) AS r_type, r['description'] AS r_description, properties(r) AS r_properties,
            m['uuid'] AS m_uuid, m['name'] AS m_name, labels(m) AS m_labels, m['description'] AS m_description, properties(m) AS m_properties
        """
        return_list = "n_uuid, n_name, n_labels, n_description, n_properties, r_uuid, r_type, r_description, r_properties, m_uuid, m_name, m_labels, m_description, m_properties"
        if by_rel_uuid:
            cypher = f"""
            MATCH (n)-[r]->(m) WHERE r['uuid'] IN $rel_uuids
            WITH n, r, m, {with_fields.strip()}
            DELETE r
            RETURN {return_list}
            """
            result = self.driver.execute_query(
                cypher, parameters_={"rel_uuids": by_rel_uuid}, database_=brain_id
            )
            for record in result.records:
                deleted.append(self._record_to_triple(record))
        for tail, pred, head in by_tip_tail:
            tail_match, tail_params = self._node_match_cypher("n", tail)
            head_match, head_params = self._node_match_cypher("m", head)
            rel_type = pred.get("name")
            if rel_type:
                rel_part = f"[r:{self._label_expression([rel_type])}]"
            else:
                rel_part = "[r]"
            cypher = f"""
            MATCH {tail_match}
            MATCH {head_match}
            MATCH (n)-{rel_part}-(m)
            WITH n, r, m, {with_fields.strip()}
            DELETE r
            RETURN {return_list}
            """
            result = self.driver.execute_query(
                cypher,
                parameters_={**tail_params, **head_params},
                database_=brain_id,
            )
            for record in result.records:
                deleted.append(self._record_to_triple(record))
        return deleted

    def _record_to_triple(self, record: Any) -> Tuple[Node, Predicate, Node]:
        return (
            Node(
                uuid=record.get("n_uuid", "") or "",
                name=record.get("n_name", "") or "",
                labels=record.get("n_labels", []) or [],
                description=record.get("n_description", "") or "",
                properties=record.get("n_properties", {}) or {},
            ),
            Predicate(
                uuid=record.get("r_uuid", "") or "",
                name=record.get("r_type", "") or "",
                description=record.get("r_description", "") or "",
                direction="neutral",
                properties=record.get("r_properties", {}) or {},
            ),
            Node(
                uuid=record.get("m_uuid", "") or "",
                name=record.get("m_name", "") or "",
                labels=record.get("m_labels", []) or [],
                description=record.get("m_description", "") or "",
                properties=record.get("m_properties", {}) or {},
            ),
        )

    def _node_match_cypher(
        self, alias: str, node: NodeDict
    ) -> Tuple[str, dict[str, Any]]:
        if not node:
            return f"({alias})", {}
        if node.get("uuid"):
            return (
                f"({alias}) WHERE {alias}['uuid'] = ${alias}_uuid",
                {f"{alias}_uuid": node["uuid"]},
            )
        labels = node.get("labels") or []
        name = node.get("name") or ""
        if labels:
            labels_part = self._label_expression(labels)
            return (
                f"({alias}:{labels_part}) WHERE {alias}['name'] = ${alias}_name",
                {f"{alias}_name": name},
            )
        if name:
            return (
                f"({alias}) WHERE {alias}['name'] = ${alias}_name",
                {f"{alias}_name": name},
            )
        return f"({alias})", {}

    def list_relationships(
        self, subject: str, object: str, brain_id: str
    ) -> list[Tuple[Node, Predicate, Node]]:
        """
        List the relationships between the subject and object.
        """
        cypher_query = """
        MATCH (n)-[r]-(m) WHERE n['uuid'] = $subject AND m['uuid'] = $object
        RETURN n['uuid'] as n_uuid, n['name'] as n_name, labels(n) as n_labels, n['description'] as n_description, properties(n) as n_properties, n['polarity'] as n_polarity, n['metadata'] as n_metadata, n['happened_at'] as n_happened_at, n['last_updated'] as n_last_updated, n['observations'] as n_observations,
        r['uuid'] as r_uuid, type(r) as r_type, r['description'] as r_description, properties(r) as r_properties, r['flow_key'] as r_flow_key, r['last_updated'] as r_last_updated, r['observations'] as r_observations, r['amount'] as r_amount,
        m['uuid'] as m_uuid, m['name'] as m_name, labels(m) as m_labels, m['description'] as m_description, properties(m) as m_properties, m['polarity'] as m_polarity, m['metadata'] as m_metadata, m['happened_at'] as m_happened_at, m['last_updated'] as m_last_updated, m['observations'] as m_observations
        """
        self.ensure_database(brain_id)
        result = self.driver.execute_query(
            cypher_query,
            parameters_={"subject": subject, "object": object},
            database_=brain_id,
        )
        return [
            (
                Node(
                    uuid=record.get("n_uuid", "") or "",
                    name=record.get("n_name", "") or "",
                    labels=record.get("n_labels", []) or [],
                    description=record.get("n_description", "") or "",
                    properties=record.get("n_properties", {}) or {},
                    polarity=record.get("n_polarity", "neutral"),
                    metadata=record.get("n_metadata", {}) or {},
                    happened_at=record.get("n_happened_at", "") or "",
                    last_updated=record.get("n_last_updated", "") or "",
                    observations=record.get("n_observations", []) or [],
                ),
                Predicate(
                    uuid=record.get("r_uuid", "") or "",
                    name=record.get("r_type", "") or "",
                    description=record.get("r_description", "") or "",
                    direction="neutral",
                    properties=record.get("r_properties", {}) or {},
                    flow_key=record.get("r_flow_key", "") or "",
                    last_updated=record.get("r_last_updated", "") or "",
                    observations=record.get("r_observations", []) or [],
                    amount=record.get("r_amount"),
                ),
                Node(
                    uuid=record.get("m_uuid", "") or "",
                    name=record.get("m_name", "") or "",
                    labels=record.get("m_labels", []) or [],
                    description=record.get("m_description", "") or "",
                    properties=record.get("m_properties", {}) or {},
                    polarity=record.get("m_polarity", "neutral"),
                    metadata=record.get("m_metadata", {}) or {},
                    happened_at=record.get("m_happened_at", "") or "",
                    last_updated=record.get("m_last_updated", "") or "",
                    observations=record.get("m_observations", []) or [],
                ),
            )
            for record in result.records
        ]


    def get_event_hub_facts(
        self,
        event_uuids: list[str],
        brain_id: str,
    ) -> List[Tuple[Node, Predicate, Node, Predicate, Node]]:
        unique = sorted({str(u) for u in event_uuids if u})
        if not unique:
            return []
        self.ensure_database(brain_id)
        brain_clause = self._shared_brain_clause("n", "m", "b")
        cypher_query = f"""
        MATCH (n)-[r]-(m)-[r2]-(b)
        WHERE m['uuid'] IN $event_uuids
        AND r2['flow_key'] = r['flow_key']
        AND type(r) <> 'HUB_BRIDGE'
        AND type(r2) <> 'HUB_BRIDGE'
        AND 'EVENT' IN labels(m)
        {brain_clause}
        RETURN
            n['uuid'] as n_uuid, n['name'] as n_name, labels(n) as n_labels, n['description'] as n_description, properties(n) as n_properties, n['polarity'] as n_polarity, n['metadata'] as n_metadata, n['happened_at'] as n_happened_at, n['last_updated'] as n_last_updated, n['observations'] as n_observations,
            r['uuid'] as r_uuid, type(r) as r_type, r['description'] as r_description, properties(r) as r_properties, r['flow_key'] as r_flow_key, r['last_updated'] as r_last_updated, r['observations'] as r_observations, r['amount'] as r_amount,
            CASE WHEN startNode(r) = n THEN 'out' ELSE 'in' END AS r_direction,
            m['uuid'] as m_uuid, m['name'] as m_name, labels(m) as m_labels, m['description'] as m_description, properties(m) as m_properties, m['polarity'] as m_polarity, m['metadata'] as m_metadata, m['happened_at'] as m_happened_at, m['last_updated'] as m_last_updated, m['observations'] as m_observations,
            r2['uuid'] as r2_uuid, type(r2) as r2_type, r2['description'] as r2_description, properties(r2) as r2_properties, r2['flow_key'] as r2_flow_key, r2['last_updated'] as r2_last_updated, r2['observations'] as r2_observations, r2['amount'] as r2_amount,
            CASE WHEN startNode(r2) = m THEN 'out' ELSE 'in' END AS r2_direction,
            b['uuid'] as b_uuid, b['name'] as b_name, labels(b) as b_labels, b['description'] as b_description, properties(b) as b_properties, b['polarity'] as b_polarity, b['metadata'] as b_metadata, b['happened_at'] as b_happened_at, b['last_updated'] as b_last_updated, b['observations'] as b_observations
        ORDER BY m_uuid, r_uuid, r2_uuid
        """
        result = self.driver.execute_query(
            cypher_query,
            parameters_=self._query_params(brain_id, event_uuids=unique),
            database_=brain_id,
        )
        return [
            (
                Node(
                    uuid=record.get("n_uuid", "") or "",
                    name=record.get("n_name", "") or "",
                    labels=record.get("n_labels", []) or [],
                    description=record.get("n_description", "") or "",
                    properties=always_dict(record.get("n_properties", {})),
                    polarity=record.get("n_polarity", "neutral"),
                    metadata=always_dict(record.get("n_metadata", {})),
                    happened_at=record.get("n_happened_at", "") or "",
                    last_updated=record.get("n_last_updated", "") or "",
                    observations=record.get("n_observations", []) or [],
                ),
                Predicate(
                    uuid=record.get("r_uuid", "") or "",
                    name=record.get("r_type", "") or "",
                    description=record.get("r_description", "") or "",
                    direction=record.get("r_direction", "neutral"),
                    properties=always_dict(record.get("r_properties", {})),
                    flow_key=record.get("r_flow_key", "") or "",
                    last_updated=record.get("r_last_updated", "") or "",
                    observations=record.get("r_observations", []) or [],
                    amount=record.get("r_amount"),
                ),
                Node(
                    uuid=record.get("m_uuid", "") or "",
                    name=record.get("m_name", "") or "",
                    labels=record.get("m_labels", []) or [],
                    description=record.get("m_description", "") or "",
                    properties=always_dict(record.get("m_properties", {})),
                    polarity=record.get("m_polarity", "neutral"),
                    metadata=always_dict(record.get("m_metadata", {})),
                    happened_at=record.get("m_happened_at", "") or "",
                    last_updated=record.get("m_last_updated", "") or "",
                    observations=record.get("m_observations", []) or [],
                ),
                Predicate(
                    uuid=record.get("r2_uuid", "") or "",
                    name=record.get("r2_type", "") or "",
                    description=record.get("r2_description", "") or "",
                    direction=record.get("r2_direction", "neutral"),
                    properties=always_dict(record.get("r2_properties", {})),
                    flow_key=record.get("r2_flow_key", "") or "",
                    last_updated=record.get("r2_last_updated", "") or "",
                    observations=record.get("r2_observations", []) or [],
                    amount=record.get("r2_amount"),
                ),
                Node(
                    uuid=record.get("b_uuid", "") or "",
                    name=record.get("b_name", "") or "",
                    labels=record.get("b_labels", []) or [],
                    description=record.get("b_description", "") or "",
                    properties=always_dict(record.get("b_properties", {})),
                    polarity=record.get("b_polarity", "neutral"),
                    metadata=always_dict(record.get("b_metadata", {})),
                    happened_at=record.get("b_happened_at", "") or "",
                    last_updated=record.get("b_last_updated", "") or "",
                    observations=record.get("b_observations", []) or [],
                ),
            )
            for record in result.records
        ]

    _HUB_BRIDGE_UNWIND_CHUNK = 2000

    def _hub_bridge_lock(self, brain_id: str) -> threading.Lock:
        """Serialize same-brain hub-bridge rebuilds in this process.

        Packed-batch persist concurrency 2 otherwise DELETE+MERGE the same
        entity clique at once (ingest time, not tokens).
        """
        guard = getattr(self, "_hub_bridge_guard", None)
        if guard is None:
            self._hub_bridge_guard = threading.Lock()
            self._hub_bridge_locks: dict[str, threading.Lock] = {}
            guard = self._hub_bridge_guard
        with guard:
            locks = self._hub_bridge_locks
            lock = locks.get(brain_id)
            if lock is None:
                lock = threading.RLock()
                locks[brain_id] = lock
            return lock

    def _merge_hub_bridges(self, brain_id: str, bridges) -> int:
        """UNWIND-batch EVENT–EVENT HUB_BRIDGE MERGEs. No extra Architect tokens."""
        if not bridges:
            return 0
        merge_brain = self._shared_brain_clause("a", "b")
        query = f"""
        UNWIND $rows AS row
        MATCH (a:EVENT {{uuid: row.event_a}})
        MATCH (b:EVENT {{uuid: row.event_b}})
        WHERE 1 = 1
        {merge_brain}
        MERGE (a)-[r:HUB_BRIDGE {{
            shared_entity: row.shared_entity
        }}]->(b)
        SET r.shared_entity_name = row.shared_entity_name,
            r.weight = row.weight,
            r.uuid = row.bridge_uuid
        """
        chunk = max(1, int(self._HUB_BRIDGE_UNWIND_CHUNK))
        for offset in range(0, len(bridges), chunk):
            rows = []
            for bridge in bridges[offset : offset + chunk]:
                rows.append(
                    {
                        "event_a": bridge.event_a,
                        "event_b": bridge.event_b,
                        "shared_entity": bridge.shared_entity,
                        "shared_entity_name": bridge.shared_entity_name,
                        "weight": float(bridge.weight),
                        "bridge_uuid": (
                            f"hub-bridge:{bridge.event_a}:{bridge.event_b}:"
                            f"{bridge.shared_entity}"
                        ),
                    }
                )
            self.driver.execute_query(
                query,
                parameters_=self._query_params(brain_id, rows=rows),
                database_=brain_id,
            )
        return len(bridges)

    def rebuild_hub_bridge_index(self, brain_id: str) -> int:
        with self._hub_bridge_lock(brain_id):
            return self._rebuild_hub_bridge_index_unlocked(brain_id)

    def _rebuild_hub_bridge_index_unlocked(self, brain_id: str) -> int:
        from src.core.saving.hub_bridges import (
            bridges_from_memberships,
            entity_event_memberships,
        )

        self.ensure_database(brain_id)
        brain_clause = self._shared_brain_clause("event", "entity")
        cypher_rows = f"""
        MATCH (event)-[r]-(entity)
        WHERE 'EVENT' IN labels(event)
          AND NOT 'EVENT' IN labels(entity)
          AND type(r) <> 'HUB_BRIDGE'
          {brain_clause}
        RETURN event['uuid'] AS event_uuid,
               entity['uuid'] AS entity_uuid,
               entity['name'] AS entity_name,
               type(r) AS rel_name
        """
        result = self.driver.execute_query(
            cypher_rows,
            parameters_=self._query_params(brain_id),
            database_=brain_id,
        )
        rows = [
            (
                str(record.get("event_uuid") or ""),
                str(record.get("entity_uuid") or ""),
                str(record.get("entity_name") or ""),
                str(record.get("rel_name") or ""),
            )
            for record in result.records
        ]
        bridges = bridges_from_memberships(entity_event_memberships(rows))
        if self._shared_database():
            delete_query = (
                "MATCH (a)-[r:HUB_BRIDGE]->(b) "
                "WHERE a.brain_id = $brain_id AND b.brain_id = $brain_id "
                "DELETE r"
            )
        else:
            delete_query = "MATCH ()-[r:HUB_BRIDGE]->() DELETE r"
        self.driver.execute_query(
            delete_query,
            parameters_=self._query_params(brain_id),
            database_=brain_id,
        )
        self._merge_hub_bridges(brain_id, bridges)
        return len(bridges)

    def refresh_hub_bridges_for_entities(
        self, brain_id: str, entity_uuids: list[str]
    ) -> int:
        with self._hub_bridge_lock(brain_id):
            return self._refresh_hub_bridges_for_entities_unlocked(
                brain_id, entity_uuids
            )

    def _refresh_hub_bridges_for_entities_unlocked(
        self, brain_id: str, entity_uuids: list[str]
    ) -> int:
        from src.core.saving.hub_bridges import (
            bridges_from_memberships,
            entity_event_memberships,
        )

        touched = sorted({str(u) for u in entity_uuids if u})
        if not touched:
            return self._rebuild_hub_bridge_index_unlocked(brain_id)

        self.ensure_database(brain_id)
        brain_clause = self._shared_brain_clause("event", "entity")
        cypher_rows = f"""
        MATCH (event)-[r]-(entity)
        WHERE 'EVENT' IN labels(event)
          AND NOT 'EVENT' IN labels(entity)
          AND type(r) <> 'HUB_BRIDGE'
          AND entity['uuid'] IN $entity_uuids
          {brain_clause}
        RETURN event['uuid'] AS event_uuid,
               entity['uuid'] AS entity_uuid,
               entity['name'] AS entity_name,
               type(r) AS rel_name
        """
        result = self.driver.execute_query(
            cypher_rows,
            parameters_=self._query_params(brain_id, entity_uuids=touched),
            database_=brain_id,
        )
        rows = [
            (
                str(record.get("event_uuid") or ""),
                str(record.get("entity_uuid") or ""),
                str(record.get("entity_name") or ""),
                str(record.get("rel_name") or ""),
            )
            for record in result.records
        ]
        bridges = bridges_from_memberships(entity_event_memberships(rows))
        if self._shared_database():
            delete_query = (
                "MATCH (a)-[r:HUB_BRIDGE]->(b) "
                "WHERE r.shared_entity IN $entity_uuids "
                "AND a.brain_id = $brain_id AND b.brain_id = $brain_id "
                "DELETE r"
            )
        else:
            delete_query = (
                "MATCH ()-[r:HUB_BRIDGE]->() "
                "WHERE r.shared_entity IN $entity_uuids "
                "DELETE r"
            )
        self.driver.execute_query(
            delete_query,
            parameters_=self._query_params(brain_id, entity_uuids=touched),
            database_=brain_id,
        )
        self._merge_hub_bridges(brain_id, bridges)
        return len(bridges)

    def get_hub_bridges(
        self,
        event_uuids: list[str],
        brain_id: str,
    ) -> list:
        from src.core.saving.hub_bridges import HubBridge

        unique = sorted({str(u) for u in event_uuids if u})
        if not unique:
            return []
        self.ensure_database(brain_id)
        brain_clause = self._shared_brain_clause("a", "b")
        result = self.driver.execute_query(
            f"""
            MATCH (a)-[r:HUB_BRIDGE]-(b)
            WHERE (a['uuid'] IN $uuids OR b['uuid'] IN $uuids)
            {brain_clause}
            RETURN a['uuid'] AS event_a,
                   b['uuid'] AS event_b,
                   r.shared_entity AS shared_entity,
                   r.shared_entity_name AS shared_entity_name,
                   r.weight AS weight
            ORDER BY a['uuid'], b['uuid'], r.shared_entity
            """,
            parameters_=self._query_params(brain_id, uuids=unique),
            database_=brain_id,
        )
        bridges: list[HubBridge] = []
        seen: set[tuple[str, str, str]] = set()
        for record in result.records:
            a = str(record.get("event_a") or "")
            b = str(record.get("event_b") or "")
            entity = str(record.get("shared_entity") or "")
            if not a or not b or a == b:
                continue
            lo, hi = (a, b) if a < b else (b, a)
            key = (lo, hi, entity)
            if key in seen:
                continue
            seen.add(key)
            bridges.append(
                HubBridge(
                    event_a=lo,
                    event_b=hi,
                    shared_entity=entity,
                    shared_entity_name=str(record.get("shared_entity_name") or ""),
                    weight=float(record.get("weight") or 1.0),
                )
            )
        return bridges

    def _page_records(self, result):
        records = getattr(result, "records", None)
        if records is not None:
            return records
        if isinstance(result, tuple):
            return result[0]
        return result or []

    def page_nodes(self, brain_id: str, *, limit: int, offset: int) -> list[Node]:
        from src.lib.graph_records import node_from_parts

        if limit <= 0:
            return []
        self.ensure_database(brain_id)
        where = "WHERE n.brain_id = $brain_id" if self._shared_database() else ""
        result = self.driver.execute_query(
            f"""
            MATCH (n)
            {where}
            RETURN n.uuid AS uuid, n.name AS name, labels(n) AS labels,
                   n.description AS description, n.happened_at AS happened_at,
                   properties(n) AS properties
            ORDER BY n.uuid
            SKIP $offset LIMIT $limit
            """,
            parameters_=self._query_params(brain_id, offset=offset, limit=limit),
            database_=brain_id,
        )
        nodes = []
        for record in self._page_records(result):
            properties = dict(record["properties"] or {})
            nodes.append(
                node_from_parts(
                    uuid=record["uuid"],
                    name=record["name"],
                    labels=record["labels"],
                    description=record["description"],
                    happened_at=record["happened_at"],
                    properties=properties,
                )
            )
        return nodes

    def page_relationships(self, brain_id: str, *, limit: int, offset: int) -> list[dict]:
        from src.lib.graph_records import relationship_from_parts

        if limit <= 0:
            return []
        self.ensure_database(brain_id)
        where = (
            "WHERE a.brain_id = $brain_id AND b.brain_id = $brain_id"
            if self._shared_database()
            else ""
        )
        result = self.driver.execute_query(
            f"""
            MATCH (a)-[r]->(b)
            {where}
            RETURN r.uuid AS uuid, type(r) AS name, a.uuid AS source_uuid,
                   b.uuid AS target_uuid, r.description AS description,
                   r.flow_key AS flow_key, properties(r) AS properties
            ORDER BY r.uuid
            SKIP $offset LIMIT $limit
            """,
            parameters_=self._query_params(brain_id, offset=offset, limit=limit),
            database_=brain_id,
        )
        relationships = []
        for record in self._page_records(result):
            relationships.append(
                relationship_from_parts(
                    uuid=record["uuid"],
                    name=record["name"],
                    source_uuid=record["source_uuid"],
                    target_uuid=record["target_uuid"],
                    description=record["description"],
                    flow_key=record["flow_key"],
                    properties=dict(record["properties"] or {}),
                )
            )
        return relationships


_neo4j_client = Neo4jClient()
