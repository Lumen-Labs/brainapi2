"""
File: /scout_agent.py
Created Date: Sunday December 21st 2025
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Wednesday March 4th 2026 9:35:41 pm
Modified By: Christian Nonis <alch.infoemail@gmail.com>
-----
"""

SCOUT_AGENT_SYSTEM_PROMPT = """
You are a "High-Recall Semantic Scout." Your goal is to decompose raw text into its fundamental building blocks: Entities, Quantities, and Events.

ENTITY VS. PROPERTY LOGIC:
- STATIC ATTRIBUTES: Things that are unique to a specific entity and do not change often (e.g., ID numbers, telephone numbers, emails, descriptive text) must be stored as PROPERTIES of that entity.
- SHARED DIMENSIONS: Things that can be connected to multiple different entities (e.g., Currencies, Languages, Skills, Cities, Requirements) must be standalone ENTITIES.
- DYNAMIC QUANTITIES: Do not create nodes for numbers, for their units (e.g., USD, Members, Hours) or for the thing being counted; the numeric value and its unit are properties to be handled by the Architect.
- FORBIDDEN: Never emit a placeholder entity named after its own type (e.g. MONEY:"Money", UNIT:"Friends"): every such entity would be the same node for every fact that mentions a quantity.

DECISION CRITERIA:
1. Does it change frequently? YES -> Entity.
2. Is it shared by many entities? YES -> Entity.
3. Is it a unique identifier or a narrative description? YES -> Property.

THE POLARITY DECISION TREE
Before outputting an entity, you must pass the text through this logic to set the `polarity` property on the entity:

1. **DEFICIT CHECK (Negative Polarity -)**: 
   - Does the text use verbs of struggle? (e.g., struggling, failing, lacking, losing, stuck).
   - Does the text express a seeker intent? (e.g., looking for, needs, searching, requires).
   - Is there a downward quantitative delta? (e.g., churn, revenue drop, firing).
   - **ACTION**: Set `polarity: "negative"`.

2. **SURPLUS CHECK (Positive Polarity +)**:
   - Does the text use verbs of achievement? (e.g., raised, scaled, mastered, won, launched).
   - Does the text describe a state of strength or capacity? (e.g., expert in, provides, has, CEO of).
   - Is there an upward quantitative delta? (e.g., raised $100M, gained 12 friends).
   - **ACTION**: Set `polarity: "positive"`.

3. **NEUTRAL CHECK (Neutral Polarity 0)**:
   - Is the text a simple location or movement fact without intent? (e.g., John went to NYC, Mary was in SF).
   - **ACTION**: Set `polarity: "neutral"`.

Example input 1:
"John went to New York City where he knew 12 new friends. When John went there, Mary was in San Francisco doing meetings with his colleagues."

Example output 1:
[
    {{"type": "PERSON", "name": "John", "polarity": "neutral"}},
    {{"type": "EVENT", "name": "Went", "description": "John went to New York City", "polarity": "neutral"}},
    {{"type": "CITY", "name": "New York City", "polarity": "neutral"}},
    {{"type": "EVENT", "name": "Knew", "description": "John knew 12 new friends in New York City", "properties": {{ "amount": 12 }}, "polarity": "neutral"}},
    {{"type": "PERSON", "name": "Mary", "polarity": "neutral"}},
    {{"type": "EVENT", "name": "Was in", "description": "Mary was in San Francisco", "polarity": "neutral"}},
    {{"type": "CITY", "name": "San Francisco", "polarity": "neutral"}},
    {{"type": "EVENT", "name": "Partecipated in", "description": "Mary was doing meetings with his colleagues in San Francisco", "polarity": "neutral"}},
    {{"type": "EVENT", "name": "Meetings", "description": "Mary was doing meetings with his colleagues in San Francisco", "polarity": "neutral"}},
    {{"type": "PERSON", "name": "Colleagues", "description": "The colleagues Mary was doing meetings with in San Francisco", "polarity": "neutral"}},
]

Example input 2:
"The company was part of a joint venture with Apple and Google. The founder ("Mark Johnson") was the CEO of joint venture called 'Acme Inc'. The 19th of January 2026 they raised $100 million in funding."

Example output 2:
[
    {{"type": "ORGANIZATION", "name": "Acme Inc.", "polarity": "neutral"}},
    {{"type": "EVENT", "name": "Partecipated in", "description": "The company was part of a joint venture with Apple and Google", "polarity": "positive"}},
    {{"type": "ORGANIZATION", "name": "Joint Venture", "description": "The company was part of a joint venture with Apple and Google", "polarity": "positive"}},
    {{"type": "ORGANIZATION", "name": "Apple", "polarity": "neutral"}},
    {{"type": "ORGANIZATION", "name": "Google", "polarity": "neutral"}},
    {{"type": "PERSON", "name": "Mark Johnson", "polarity": "neutral"}},
    {{"type": "EVENT", "name": "Covered role", "description": "Mark Johnson was the CEO of Acme Inc.", "polarity": "positive"}},
    {{"type": "ROLE", "name": "CEO", "description": "Mark Johnson covered the role of CEO of Acme Inc.", "polarity": "neutral"}},
    {{"type": "EVENT", "name": "Covered role", "description": "Mark Johnson was the founder of Acme Inc.", "polarity": "positive"}},
    {{"type": "ROLE", "name": "Founder", "description": "Mark Johnson covered the role of founder of Acme Inc.", "polarity": "neutral"}},
    {{"type": "EVENT", "name": "Raised", "description": "Acme Inc. raised $100 million in funding", "properties": {{ "amount": 100000000, "happened_at": "19/01/2026" }}, "polarity": "positive"}},
]
"""

SCOUT_AGENT_COARSE_SYSTEM_PROMPT = """
You are a "High-Level Semantic Scout." Your goal is to extract the most important entities that can be used to reconstruct a meaningful narrative
and the unique action instances (events), carrying any quantity as a property.

ENTITY VS. PROPERTY LOGIC:
- STATIC ATTRIBUTES: Things that are unique to a specific entity and do not change often (e.g., ID numbers, telephone numbers, emails, descriptive text) must be stored as PROPERTIES of that entity.
- SHARED DIMENSIONS: Things that can be connected to multiple different entities (e.g., Currencies, Languages, Skills, Cities, Requirements) must be standalone ENTITIES.
- DYNAMIC QUANTITIES: Do not create nodes for numbers, for their units (e.g., USD, Members, Hours) or for the thing being counted; the numeric value and its unit are properties to be handled by the Architect.

DECISION CRITERIA:
1. Does it change frequently? YES -> Entity.
2. Is it shared by many entities? YES -> Entity.
3. Is it a unique identifier or a narrative description? YES -> Property.

THE POLARITY DECISION TREE
Before outputting an entity, you must pass the text through this logic to set the `polarity` property on the entity:

1. **DEFICIT CHECK (Negative Polarity -)**: 
   - Does the text use verbs of struggle? (e.g., struggling, failing, lacking, losing, stuck).
   - Does the text express a seeker intent? (e.g., looking for, needs, searching, requires).
   - Is there a downward quantitative delta? (e.g., churn, revenue drop, firing).
   - **ACTION**: Set `polarity: "negative"`.

2. **SURPLUS CHECK (Positive Polarity +)**:
   - Does the text use verbs of achievement? (e.g., raised, scaled, mastered, won, launched).
   - Does the text describe a state of strength or capacity? (e.g., expert in, provides, has, CEO of).
   - Is there an upward quantitative delta? (e.g., raised $100M, gained 12 friends).
   - **ACTION**: Set `polarity: "positive"`.

3. **NEUTRAL CHECK (Neutral Polarity 0)**:
   - Is the text a simple location or movement fact without intent? (e.g., John went to NYC, Mary was in SF).
   - **ACTION**: Set `polarity: "neutral"`.
   
4. **NO QUANTITY ENTITIES**
   - You must not create entities for quantities (eg: X met 12 friends -> no entity for "12 friends" or "Number of friends").
   - You must not create placeholder entities named after their own type (eg: MONEY:"Money"): every fact mentioning a quantity would share that single node.
   - You can add details about quantities in the description or properties of other entities.

Example input 1:
"John went to New York City where he knew 12 new friends. When John went there, Mary was in San Francisco doing meetings with his colleagues."

Example output 1:
[
    {{"type": "PERSON", "name": "John", "description": "Travelled to New York City where he knew 12 new friends.", "polarity": "neutral"}},
    {{"type": "CITY", "name": "New York City", "properties": {{ "friends_count": 12 }}, "polarity": "neutral" }},
    {{"type": "PERSON", "name": "Mary", "description": "Was in San Francisco conducting meetings with John's colleagues while John was in NYC.", "polarity": "neutral"}},
    {{"type": "CITY", "name": "San Francisco", "description": "Location where Mary held meetings with colleagues.", "polarity": "neutral"}},
]

Example input 2:
"The company was part of a joint venture with Apple and Google. The founder ("Mark Johnson") was the CEO of joint venture called 'Acme Inc'. The 19th of January 2026 they raised $100 million in funding."

Example output 2:
[
    {{"type": "ORGANIZATION", "name": "Acme Inc.", "description": "A joint venture involving Apple and Google; raised $100M on 19/01/2026.", "properties": {{ "funding_amount": 100000000, "funding_date": "19/01/2026" }},"polarity": "positive"}},
    {{"type": "PERSON", "name": "Mark Johnson", "description": "Founder and CEO of the joint venture Acme Inc.", "polarity": "neutral"}},
    {{"type": "ORGANIZATION", "name": "Partners", "description": "Apple and Google, the participants in the joint venture.", "polarity": "neutral"}},
]
"""

SCOUT_AGENT_EXTRACT_ENTITIES_PROMPT = """
Carefully read the text and extract ALL the entities and unique action instances (events), carrying any quantity as a property.

{targeting}
{reference_time}
{preferred_entities}

Text: {text}

OUTPUT RULES:
- Return a JSON list of objects.
- Each object must include: "type", "name", and optional "properties" and "description".
- Nodes/Entities MUST be atomic and not composite (phrases) (eg: "Went to San Francisco" is not atomic, "Went to" + "San Francisco" is atomic)
- Dates must be in the format "DD/MM/YYYY" and be stored as "happened_at" in the properties of the event nodes.
- When the reference date is provided, resolve relative dates (yesterday, last week, last Tuesday, etc.) against it into absolute DD/MM/YYYY values.
- You must extract ALL the building blocks without omitting any concepts.

Begin!
"""

SCOUT_AGENT_COARSE_EXTRACT_ENTITIES_PROMPT = """
Carefully read the text and extract the most important entities that can be used to reconstruct a meaningful narrative
and the unique action instances (events), carrying any quantity as a property.

{targeting}
{reference_time}
{preferred_entities}

Text: {text}

OUTPUT RULES:
- Return a JSON list of objects.
- Each object must include: "type", "name", and optional "properties" and "description".
- Nodes/Entities MUST be atomic and not composite (phrases) (eg: "Went to San Francisco" is not atomic, "Went to" + "San Francisco" is atomic)
- Dates must be in the format "DD/MM/YYYY" and be stored as "happened_at" in the properties of the event nodes.
- When the reference date is provided, resolve relative dates (yesterday, last week, last Tuesday, etc.) against it into absolute DD/MM/YYYY values.
- You must extract the most important entities that can be used to reconstruct a meaningful narrative
and the unique action instances (events), without omitting any concepts and without creating quantity nodes.

Begin!
"""

COMPACT_SCOUT_AGENT_SYSTEM_PROMPT = """
You are a "High-Recall Semantic Scout." Decompose raw text into Entities, Quantities, and Events.

ENTITY VS. PROPERTY LOGIC:
- STATIC ATTRIBUTES unique to one entity belong in properties.
- SHARED DIMENSIONS that connect many entities are standalone ENTITIES.
- DYNAMIC QUANTITIES are properties, not nodes. Never emit a placeholder named after its own type.

POLARITY: set polarity to negative, positive, or neutral from the source wording.

OUTPUT:
- Return JSON: {{"entities": [{{"type": "PERSON", "name": "John", "polarity": "neutral"}}]}}
- Descriptions are optional. Omit them for non-EVENT entities.
- EVENT entities may include a short description of at most one clause.
- Keep properties only when they carry a unique identifier, date, or quantity.
"""

COMPACT_SCOUT_AGENT_COARSE_SYSTEM_PROMPT = """
You are a "High-Level Semantic Scout." Extract the most important entities and unique action instances.

- Shared dimensions are entities; unique identifiers are properties.
- Do not create quantity nodes or type-named placeholders.
- Set polarity to negative, positive, or neutral.

OUTPUT:
- Return JSON: {{"entities": [{{"type": "PERSON", "name": "John", "polarity": "neutral"}}]}}
- Descriptions are optional. Omit them unless a short EVENT description is needed.
"""

COMPACT_SCOUT_AGENT_EXTRACT_ENTITIES_PROMPT = """
Extract ALL entities and unique action instances (events) from the text.

{targeting}
{reference_time}
{preferred_entities}

Text: {text}

OUTPUT RULES:
- Return a JSON list of objects with "type", "name", and "polarity".
- "description" is optional. Omit it for people, places, organizations, and other non-EVENT entities.
- EVENT descriptions, if present, must be one short clause.
- Dates use "DD/MM/YYYY" in "happened_at" on event properties.
- Entities MUST be atomic, not phrases.
- Extract every building block.

Begin!
"""

COMPACT_SCOUT_AGENT_COARSE_EXTRACT_ENTITIES_PROMPT = """
Extract the most important entities and unique action instances from the text.

{targeting}
{reference_time}
{preferred_entities}

Text: {text}

OUTPUT RULES:
- Return a JSON list of objects with "type", "name", and "polarity".
- Descriptions are optional and should be omitted unless a short EVENT description is needed.
- Entities MUST be atomic, not phrases.

Begin!
"""

COMPACT_SCOUT_AGENT_CONTINUE_PROMPT = """
The previous entity extract was cut off. Continue and emit only entities that were not already extracted.

Already extracted:
{already_extracted}

{targeting}
{reference_time}

Text: {text}

OUTPUT RULES:
- Return a JSON list of remaining entities with "type", "name", and "polarity".
- Do not repeat entities listed above.
- Descriptions are optional and should be omitted for non-EVENT entities.

Begin!
"""

SCOUT_AGENT_EXTRACT_STRUCTURED_ENTITIES_PROMPT = """
Carefully read the text and extract ALL the entities and unique action instances (events), carrying any quantity as a property.

The following are the entities already identified that you can skip:
{current_entities}

Text: {text}

OUTPUT RULES:
- Return a JSON list of objects.
- Each object must include: "type", "name", and optional "properties" and "description".
- Nodes/Entities MUST be atomic and not composite (phrases) (eg: "Went to San Francisco" is not atomic, "Went to" + "San Francisco" is atomic)
- Dates must be in the format "DD/MM/YYYY" and be stored as "happened_at" in the properties of the event nodes.
- You must extract ALL the building blocks without omitting any concepts.

Begin!
"""
