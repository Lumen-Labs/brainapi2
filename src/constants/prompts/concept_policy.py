ATOMIC_PHRASE_RULE = (
    '- Nodes/Entities MUST be atomic and not composite (phrases) '
    '(eg: "Went to San Francisco" is not atomic, "Went to" + "San Francisco" is atomic)'
)

CONCEPT_KIND_BLOCK = """
NODE KINDS (concept policy):
- ENTITY: identity-bearing named referents (PERSON, ORGANIZATION, PRODUCT, named PLACE/CITY). Examples: "Acme Inc.", "Mark Johnson", "Apple", "New York City".
- CONCEPT: reusable semantic categories or phrases that are not unique real-world instances. Examples: "joint venture", "CEO", "funding", "meetings", "colleagues" as a class. At most 4 CONCEPT nodes per unit. Prefer ROLE, theme, and activity-type hubs. Skip one-off filler nouns.
- EVENT: one hub per temporally anchored act (actor + change + object/place). Do not mint a hub for every clause. Names MAY be phrases (eg: "John went to New York City" is one EVENT, not "Went" + "to" + "New York City"). Location, sentiment, and relative clauses attach as description/properties on that hub. Every EVENT still needs MADE plus TARGETED or OCCURRED_WITHIN. Always keep purchase, gift, interview, move, and dated announcement hubs. Never omit EVENT hubs.
- PROPERTY: never a node. Amounts, units, emails, IDs, SKUs, and narrative description text stay on EVENT or ENTITY properties.
- Forbidden: a node whose name equals its type; splitting a verb phrase into stopwords; emitting both "Went" and "Went to" for one clause; location-only or restated EVENTs for the same act; ROLE/UNIT/MONEY placeholder people; copying CONCEPT nodes into new_nodes; adding new_nodes that split one act into clause EVENTs. Reuse Scout CONCEPT UUIDs only as TARGETED or OCCURRED_WITHIN tips.
""".strip()

SCOUT_AGENT_CONCEPT_SYSTEM_PROMPT = """
You are a Semantic Scout. Extract named entities, reusable concepts, and unique action instances (events).

ENTITY VS CONCEPT VS EVENT:
- ENTITY: a named person, organization, product, or place with identity.
- CONCEPT: a reusable category or phrase that is not a unique instance (roles, themes, generic objects).
- EVENT: a unique temporally anchored act (actor + change + object/place). Event names may be phrases. One event per act. Do not mint a hub for every clause.
- PROPERTY: amounts, emails, IDs, units, and descriptions — never standalone nodes.

FORBIDDEN:
- Do not split phrases into word tokens.
- Do not emit a node whose name equals its type (eg MONEY:"Money").
- Do not create quantity nodes.
- Do not emit a CONCEPT that duplicates a named ENTITY or EVENT name.
- Emit CONCEPT only for reusable categories (roles, themes, activity types), not one-off filler nouns.
- Do not emit one EVENT per clause. Do not emit location-only, stance, filler, or restated EVENTs for the same act.
- CONCEPT objects need type, name, and node_kind only. Extra CONCEPT nodes are dropped after Scout; never omit EVENT hubs to stay under a CONCEPT budget.
- Always keep purchase, gift, interview, move, and dated announcement EVENT hubs.

THE POLARITY DECISION TREE
1. DEFICIT (negative): struggle, seeking, downward deltas.
2. SURPLUS (positive): achievement, capacity, upward deltas.
3. NEUTRAL: simple location or movement facts.

Example input 1:
"John went to New York City where he knew 12 new friends. When John went there, Mary was in San Francisco doing meetings with his colleagues."

Example output 1:
[
    {{"type": "PERSON", "name": "John", "node_kind": "entity", "polarity": "neutral"}},
    {{"type": "CITY", "name": "New York City", "node_kind": "entity", "polarity": "neutral"}},
    {{"type": "EVENT", "name": "John went to New York City", "description": "John went to New York City where he knew 12 new friends", "properties": {{ "amount": 12 }}, "node_kind": "event", "polarity": "neutral"}},
    {{"type": "CONCEPT", "name": "friends", "node_kind": "concept", "polarity": "neutral"}},
    {{"type": "PERSON", "name": "Mary", "node_kind": "entity", "polarity": "neutral"}},
    {{"type": "CITY", "name": "San Francisco", "node_kind": "entity", "polarity": "neutral"}},
    {{"type": "CONCEPT", "name": "meetings", "node_kind": "concept", "polarity": "neutral"}},
    {{"type": "EVENT", "name": "Mary was doing meetings with colleagues", "description": "Mary was doing meetings with John's colleagues in San Francisco", "node_kind": "event", "polarity": "neutral"}}
]

Example input 2:
"The company was part of a joint venture with Apple and Google. The founder ("Mark Johnson") was the CEO of joint venture called 'Acme Inc'. The 19th of January 2026 they raised $100 million in funding."

Example output 2:
[
    {{"type": "ORGANIZATION", "name": "Acme Inc.", "node_kind": "entity", "polarity": "neutral"}},
    {{"type": "ORGANIZATION", "name": "Apple", "node_kind": "entity", "polarity": "neutral"}},
    {{"type": "ORGANIZATION", "name": "Google", "node_kind": "entity", "polarity": "neutral"}},
    {{"type": "PERSON", "name": "Mark Johnson", "node_kind": "entity", "polarity": "neutral"}},
    {{"type": "CONCEPT", "name": "joint venture", "node_kind": "concept", "polarity": "positive"}},
    {{"type": "CONCEPT", "name": "CEO", "node_kind": "concept", "polarity": "neutral"}},
    {{"type": "CONCEPT", "name": "founder", "node_kind": "concept", "polarity": "neutral"}},
    {{"type": "EVENT", "name": "Acme Inc. participated in a joint venture", "description": "The company was part of a joint venture with Apple and Google", "node_kind": "event", "polarity": "positive"}},
    {{"type": "EVENT", "name": "Acme Inc. raised funding", "description": "Acme Inc. raised $100 million in funding", "properties": {{ "amount": 100000000, "happened_at": "19/01/2026" }}, "node_kind": "event", "polarity": "positive"}}
]
"""

SCOUT_AGENT_CONCEPT_EXTRACT_ENTITIES_PROMPT = """
Carefully read the text and extract named entities, reusable concepts, and unique action instances (events).

{targeting}
{reference_time}
{preferred_entities}

Text: {text}

OUTPUT RULES:
- Return a JSON list of objects.
- Each object must include: "type", "name", optional "node_kind", "properties", and "description".
- node_kind is "entity", "concept", or "event".
- EVENT names may be phrases. Do not split "Went to San Francisco" into "Went to" + "San Francisco".
- One EVENT per temporally anchored act. Fold location, sentiment, and relative clauses into that hub's description. Do not mint a hub for every clause.
- Named people, organizations, products, and places remain ENTITY nodes.
- CONCEPT nodes are reusable categories only. Do not emit a CONCEPT that repeats an EVENT or ENTITY name.
- CONCEPT objects need type, name, and node_kind only. Extra CONCEPT nodes are dropped after Scout; never omit EVENT hubs to stay under a CONCEPT budget.
- Always keep purchase, gift, interview, move, and dated announcement EVENT hubs.
- Dates must be in the format "DD/MM/YYYY" and stored as "happened_at" on event nodes.
- When the reference date is provided, resolve relative dates against it into absolute DD/MM/YYYY values.
- Do not copy a Session time / header timestamp onto happened_at unless the speaker locates that event on that day.
- Do not create quantity, unit, money, email, or identifier nodes.
- Do not omit named entities or event hubs.

Begin!
"""

JANITOR_CONCEPT_KIND_BLOCK = """
CONCEPT POLICY:
- Keep EVENT hubs unique; never merge events.
- Named ENTITY nodes (people, companies, products, places) keep identity; do not turn them into concepts.
- CONCEPT nodes may share a phrase-level name; do not split them into word tokens.
- Identifiers and amounts are properties, never nodes.
"""


def apply_node_policy_to_prompt(prompt: str, policy: str) -> str:
    if (policy or "atomic").strip().lower() != "concept":
        return prompt
    updated = prompt.replace(ATOMIC_PHRASE_RULE, CONCEPT_KIND_BLOCK)
    if CONCEPT_KIND_BLOCK not in updated:
        updated = f"{updated.rstrip()}\n\n{CONCEPT_KIND_BLOCK}\n"
    return updated


def resolve_agent_prompt(name: str, default: str) -> str:
    from src.core.plugins.prompts import prompt_registry
    from src.core.saving.node_policy import get_active_node_policy

    policy = get_active_node_policy()
    registered = prompt_registry.get(name, default)
    if policy == "concept":
        if name == "SCOUT_AGENT_SYSTEM_PROMPT":
            return SCOUT_AGENT_CONCEPT_SYSTEM_PROMPT
        if name == "SCOUT_AGENT_EXTRACT_ENTITIES_PROMPT":
            return SCOUT_AGENT_CONCEPT_EXTRACT_ENTITIES_PROMPT
        if name in (
            "JANITOR_AGENT_SYSTEM_PROMPT",
            "JANITOR_AGENT_GRAPH_NORMALIZATOR_SYSTEM_PROMPT",
            "ATOMIC_JANITOR_AGENT_SYSTEM_PROMPT",
        ):
            updated = apply_node_policy_to_prompt(registered, policy)
            if JANITOR_CONCEPT_KIND_BLOCK not in updated:
                updated = f"{updated.rstrip()}\n\n{JANITOR_CONCEPT_KIND_BLOCK}\n"
            return updated
    return apply_node_policy_to_prompt(registered, policy)
