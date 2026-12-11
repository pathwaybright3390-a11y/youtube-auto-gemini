
Python

"""Multi-stage topic discovery for Cosmic Curious."""
from __future__ import annotations

import math
import random
import re

from src.agents.orchestrator import run_json_batch


RANDOM_DISCOVERY_CATEGORIES = (
    "deep-sea animals",
    "birds and aerial adaptations",
    "insects and invertebrates",
    "reptiles and amphibians",
    "unusual animal senses",
    "camouflage and mimicry",
    "migration and navigation",
    "animal intelligence",
    "symbiosis and parasites",
    "nocturnal animals",
    "animal engineering",
    "extreme survival",
    "venom and biological defenses",
    "unusual anatomy",
    "freshwater wildlife",
    "island species",
    "animal communication",
)


def _clean(value, limit=240):
    return str(value or "").strip()[:limit]


def _norm(value):
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


def _score(value):
    """Return a finite score bounded to the 1–10 scale."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return 1.0
    if not math.isfinite(number):
        return 1.0
    return min(10.0, max(1.0, number))


def _validated_indexes(raw, expected, stage):
    """Require exactly one valid evaluation for every input index."""
    if not isinstance(raw, list):
        raise RuntimeError(f"{stage} did not return a results list.")

    by_index = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            index = int(item.get("index"))
        except (TypeError, ValueError, OverflowError):
            continue

        if index not in expected:
            continue
        if index in by_index:
            raise RuntimeError(
                f"{stage} returned duplicate index {index}."
            )
        by_index[index] = item

    missing = expected - set(by_index)
    if missing:
        raise RuntimeError(
            f"{stage} omitted indexes: {sorted(missing)}."
        )
    return by_index


def _used_binomials(used_species):
    result = set()
    for item in used_species:
        text = str(item).strip()
        match = re.search(
            r"\(([A-Z][a-z-]+\s+[a-z][a-z-]+)\)",
            text,
        )
        if match:
            result.add(_norm(match.group(1)))
        elif re.fullmatch(
            r"[A-Z][a-z-]+\s+[a-z][a-z-]+",
            text,
        ):
            result.add(_norm(text))
        elif _norm(text) in {
            "archerfish",
            "bandedarcherfish",
            "spottedarcherfish",
            "tigerarcherfish",
        }:
            result.add("toxotesjaculatrix")
    return result


def _used_common_names(used_species):
    names = set()
    for item in used_species:
        common = re.sub(
            r"\s*\([^)]*\)\s*$",
            "",
            str(item),
        ).strip()
        if common:
            names.add(_norm(common))
    return names


def search_directions(
    config,
    signals,
    used_topics,
    used_species,
    winner_context,
    count=20,
):
    result = run_json_batch(
        "Topic Search",
        "Discover broad research directions for an animal and wildlife Shorts channel.",
        f"""
Find exactly {count} distinct topic directions. A direction is a broad
research area or viewer-interest angle, NOT a finished video title or
single species fact. Use the channel's real Analytics and Winner Hunter
patterns where available, but include genuinely new directions too.
Blend current YouTube/Reddit signals, proven channel patterns, and fresh
animal categories, habitats, abilities and behaviors. Do not copy previous
topics. No space, astronomy or unrelated science.
Return ONLY {{"directions":[{{"direction":"...","category":"...",
"viewer_angle":"...","reason":"..."}}]}}
CHANNEL: {config.get('display_name', 'Cosmic Curious')}
NICHE: Animals & wildlife facts
WINNER HUNTER / ANALYTICS:
{winner_context or "(unavailable this run)"}
LIVE SIGNALS:
{chr(10).join('- ' + str(x) for x in signals[:30]) or "(none)"}
USED TOPICS:
{chr(10).join('- ' + str(x) for x in used_topics[-150:]) or "(none)"}
ALL-TIME USED SPECIES:
{chr(10).join('- ' + str(x) for x in used_species) or "(none)"}
""",
        "Return distinct research directions, not finished topics.",
        max_output_tokens=3500,
    )

    raw = result.get("directions", []) if isinstance(result, dict) else []
    output, seen = [], set()

    for item in raw:
        if not isinstance(item, dict):
            continue
        direction = _clean(item.get("direction"), 180)
        key = _norm(direction)
        if direction and key not in seen:
            seen.add(key)
            output.append({
                "direction": direction,
                "category": _clean(item.get("category"), 80),
                "viewer_angle": _clean(item.get("viewer_angle"), 180),
                "reason": _clean(item.get("reason"), 180),
            })

    if len(output) < 5:
        raise RuntimeError(
            f"Topic Search returned only {len(output)} usable directions."
        )
    return output


def topic_search_qa(
    directions,
    winner_context,
    used_topics,
    used_species,
):
    packed = "\n\n".join(
        f"INDEX: {i}\nDIRECTION: {item['direction']}\n"
        f"CATEGORY: {item['category']}\n"
        f"VIEWER ANGLE: {item['viewer_angle']}"
        for i, item in enumerate(directions, 1)
    )

    result = run_json_batch(
        "Topic Search QA",
        "Evaluate every research direction for a wildlife Shorts channel using real performance evidence.",
        f"""
Evaluate EVERY direction. Use Analytics and Winner Hunter evidence as an
important signal, but preserve exploration. Score analytics_fit, curiosity,
novelty, visual_potential, factual_potential and diversity from 1-10.
PASS viable directions. REJECT only off-niche, repetitive, misleading or
unworkably vague directions. Do not reject an experimental direction only
because it lacks historical data.
Return exactly one result for every input index:
{{"results":[{{"index":1,"verdict":"PASS",
"analytics_fit":8,"curiosity":8,"novelty":8,
"visual_potential":8,"factual_potential":8,
"diversity":8,"reason":"short"}}]}}
WINNER HUNTER / ANALYTICS:
{winner_context or "(unavailable)"}
USED TOPICS:
{chr(10).join('- ' + str(x) for x in used_topics[-150:]) or "(none)"}
USED SPECIES:
{chr(10).join('- ' + str(x) for x in used_species) or "(none)"}
DIRECTIONS:
{packed}
""",
        "Evaluate all directions, including experimental ones.",
        max_output_tokens=5000,
    )

    raw = result.get("results", []) if isinstance(result, dict) else []
    by_index = _validated_indexes(
        raw,
        set(range(1, len(directions) + 1)),
        "Topic Search QA",
    )

    weights = {
        "analytics_fit": 0.25,
        "curiosity": 0.20,
        "novelty": 0.15,
        "visual_potential": 0.15,
        "factual_potential": 0.15,
        "diversity": 0.10,
    }

    approved = []
    for index, direction in enumerate(directions, 1):
        review = by_index[index]
        if str(review.get("verdict", "")).upper() != "PASS":
            continue

        metrics = {
            key: _score(review.get(key, 1))
            for key in weights
        }
        score = sum(
            metrics[key] * weight
            for key, weight in weights.items()
        )
        approved.append({
            **direction,
            "topic_search_score": round(score, 2),
            "topic_search_metrics": metrics,
            "topic_search_reason": _clean(review.get("reason"), 180),
        })

    approved.sort(
        key=lambda item: item["topic_search_score"],
        reverse=True,
    )
    if not approved:
        raise RuntimeError("Topic Search QA rejected every direction.")
    return approved[:8]


def generate_queries(
    selected_directions,
    count=24,
    random_count=8,
    winner_context=None,
):
    if count < 1:
        raise ValueError("Query count must be at least one.")

    random_count = min(max(0, random_count), count)
    direction_count = count - random_count

    if direction_count and not selected_directions:
        raise RuntimeError(
            "Cannot create direction prompts without approved directions."
        )

    categories = random.SystemRandom().sample(
        list(RANDOM_DISCOVERY_CATEGORIES),
        k=min(random_count, len(RANDOM_DISCOVERY_CATEGORIES)),
    )

    direction_text = "\n".join(
        f"- {item['direction']} | {item.get('viewer_angle', '')}"
        for item in selected_directions
    )

    result = run_json_batch(
        "AI Topic Query Generator",
        "Create instructions for a second AI to discover concrete wildlife video topics.",
        f"""
Create exactly {count} prompts for the next AI topic generator.
Create {direction_count} direction-based prompts and {random_count}
independent random-discovery prompts.
Random-discovery prompts must not depend on Analytics winners or selected
directions. These are prompts to another AI, not finished topics or URLs.
Each prompt should ask for one specific real species and a surprising,
verifiable behavior, adaptation or mechanism.
Return ONLY {{"queries":[{{"query":"...","source":"direction",
"direction":"..."}}]}}
WINNER HUNTER / ANALYTICS:
{winner_context or "(unavailable)"}
APPROVED DIRECTIONS:
{direction_text or "(none)"}
RANDOM DISCOVERY CATEGORIES:
{chr(10).join('- ' + item for item in categories) or "(none)"}
""",
        "Ensure the exact direction and random-discovery mix is present.",
        max_output_tokens=3500,
    )

    raw = result.get("queries", []) if isinstance(result, dict) else []
    queries, seen = [], set()

    for item in raw:
        if not isinstance(item, dict):
            continue
        query = _clean(item.get("query"), 500)
        key = _norm(query)
        if not query or key in seen:
            continue

        source = str(item.get("source", "")).casefold()
        if source not in {"direction", "random_discovery"}:
            source = "direction"

        seen.add(key)
        queries.append({
            "query": query,
            "source": source,
            "direction": _clean(item.get("direction"), 180),
        })

    queries = queries[:count]

    def add_query(query, source, direction):
        key = _norm(query)
        if key in seen:
            return False
        seen.add(key)
        queries.append({
            "query": query,
            "source": source,
            "direction": direction,
        })
        return True

    random_added = sum(
        item["source"] == "random_discovery" for item in queries
    )
    for category in categories:
        if random_added >= random_count:
            break
        query = (
            "Independently discover a fresh, specific and scientifically "
            f"defensible animal Shorts topic from {category}. Choose a real "
            "species and one surprising factual reveal; do not imitate winners."
        )
        if len(queries) >= count:
            replace_index = next(
                (
                    i for i in range(len(queries) - 1, -1, -1)
                    if queries[i]["source"] == "direction"
                ),
                None,
            )
            if replace_index is None:
                break
            queries.pop(replace_index)
        if add_query(query, "random_discovery", category):
            random_added += 1

    direction_added = sum(
        item["source"] == "direction" for item in queries
    )
    direction_index = 0

    while direction_added < direction_count:
        direction = selected_directions[
            direction_index % len(selected_directions)
        ]
        direction_index += 1
        query = (
            "Find a concrete, surprising and scientifically defensible "
            "animal Shorts topic based specifically on this approved "
            f"direction: {direction['direction']}. Variation "
            f"{direction_index}; choose a fresh species and factual reveal."
        )

        if len(queries) >= count:
            replace_index = next(
                (
                    i for i in range(len(queries) - 1, -1, -1)
                    if queries[i]["source"] == "random_discovery"
                ),
                None,
            )
            if replace_index is None:
                break
            current_random = sum(
                item["source"] == "random_discovery" for item in queries
            )
            if current_random <= random_count:
                break
            queries.pop(replace_index)

        if add_query(
            query,
            "direction",
            direction["direction"],
        ):
            direction_added += 1

    random_added = sum(
        item["source"] == "random_discovery" for item in queries
    )
    direction_added = sum(
        item["source"] == "direction" for item in queries
    )

    if (
        len(queries) != count
        or random_added != random_count
        or direction_added != direction_count
    ):
        raise RuntimeError(
            "AI Topic Query Generator could not produce the required mix "
            f"({direction_added} direction, {random_added} random)."
        )

    return queries


def rank_queries(
    queries,
    winner_context,
    used_topics,
    used_species,
    top_n=10,
):
    """Score every prompt and retain a strong, diverse top group."""
    if top_n < 1 or len(queries) < top_n:
        raise RuntimeError(
            f"AI Topic Query Generator produced {len(queries)} prompts; "
            f"{top_n} are required for query ranking."
        )

    packed = "\n\n".join(
        f"INDEX: {i}\nSOURCE: {item['source']}\n"
        f"QUERY: {item['query']}\nDIRECTION: {item.get('direction', '')}"
        for i, item in enumerate(queries, 1)
    )

    result = run_json_batch(
        "AI Topic Query QA",
        "Rank generated research prompts by their ability to produce high-performing, original animal Shorts topics.",
        f"""
Evaluate EVERY generated query.
Use real Winner Hunter / Analytics evidence as the primary strategic
signal, but preserve discovery diversity.
Do not repeat winning titles or facts. Each selected query must lead to a
new topic and distinct factual angle.
Score each query from 1-10 on analytics_fit, curiosity, novelty,
specificity, visual_potential, factual_potential and diversity.
Reject only off-niche, duplicate, vague, misleading or unverifiable queries.
Return exactly one result for every input index, including rejected ones.
Return ONLY:
{{"results":[{{"index":1,"verdict":"PASS",
"analytics_fit":8,"curiosity":8,"novelty":8,"specificity":8,
"visual_potential":8,"factual_potential":8,"diversity":8,
"reason":"short"}}]}}
WINNER HUNTER / ANALYTICS:
{winner_context or "(unavailable)"}
USED TOPICS:
{chr(10).join('- ' + str(x) for x in used_topics[-150:]) or "(none)"}
ALL-TIME USED SPECIES:
{chr(10).join('- ' + str(x) for x in used_species) or "(none)"}
GENERATED QUERIES:
{packed}
""",
        "Return a complete evaluation for every query index.",
        max_output_tokens=5000,
    )

    raw = result.get("results", []) if isinstance(result, dict) else []
    by_index = _validated_indexes(
        raw,
        set(range(1, len(queries) + 1)),
        "AI Topic Query QA",
    )

    weights = {
        "analytics_fit": 0.25,
        "curiosity": 0.20,
        "novelty": 0.15,
        "specificity": 0.10,
        "visual_potential": 0.10,
        "factual_potential": 0.10,
        "diversity": 0.10,
    }

    ranked = []
    for index, query in enumerate(queries, 1):
        review = by_index[index]
        if str(review.get("verdict", "")).upper() != "PASS":
            continue

        metrics = {
            key: _score(review.get(key, 1))
            for key in weights
        }
        score = sum(
            metrics[key] * weight
            for key, weight in weights.items()
        )
        ranked.append({
            **query,
            "query_score": round(score, 2),
            "_sort_score": score,
            "query_metrics": metrics,
            "query_reason": _clean(review.get("reason"), 180),
        })

    ranked.sort(
        key=lambda item: (
            item["_sort_score"],
            sum(item["query_metrics"].values()),
        ),
        reverse=True,
    )

    if len(ranked) < top_n:
        raise RuntimeError(
            f"AI Topic Query QA approved only {len(ranked)} queries; "
            f"{top_n} are required."
        )

    # Reserve up to one-third of the selected prompts for independent discovery
    # when enough random-discovery prompts passed QA.
    random_ranked = [
        item for item in ranked
        if item["source"] == "random_discovery"
    ]
    required_random = min(
        math.ceil(top_n / 3),
        len(random_ranked),
    )

    selected = random_ranked[:required_random]
    selected_ids = {id(item) for item in selected}

    for item in ranked:
        if len(selected) >= top_n:
            break
        if id(item) not in selected_ids:
            selected.append(item)
            selected_ids.add(id(item))

    selected.sort(key=lambda item: item["_sort_score"], reverse=True)

    for item in selected:
        item.pop("_sort_score", None)

    print(
        f"AI Topic Query QA: evaluated {len(queries)} prompts; "
        f"selected {len(selected)}, including "
        f"{sum(x['source'] == 'random_discovery' for x in selected)} "
        "random-discovery prompts."
    )
    return selected


def generate_actual_topics(
    config,
    queries,
    used_topics,
    used_species,
    count=30,
):
    query_text = "\n".join(
        f"QUERY INDEX: {i}\nSOURCE: {item['source'].upper()}\n"
        f"PROMPT: {item['query']}"
        for i, item in enumerate(queries, 1)
    )

    result = run_json_batch(
        "AI Topic Generation",
        "Generate specific, accurate, high-retention animal and wildlife Shorts topics.",
        f"""
Generate up to {count} concrete topics using ONLY the selected prompts.
Aim for at least one third of topics from random discovery.
For EVERY topic include:
topic, animal, scientific_name, curiosity, novelty, visual,
science_confidence, reason and source_query_index.
source_query_index MUST be the exact QUERY INDEX shown below.
The source category must be inherited from that indexed query.
Return ONLY:
{{"topics":[{{"topic":"...","animal":"...","scientific_name":"Genus species",
"curiosity":8,"novelty":8,"visual":8,"science_confidence":9,
"reason":"...","source_query_index":1}}]}}
Every topic must describe a real species and defensible fact.
The topic text must clearly name the animal.
Never reuse a species below or repeat a species in this batch.
Scientific name must be a real binomial matching the common name.
Do not invent abilities, measurements, studies or discoveries.
No astronomy, space or unrelated science. Avoid used topics.
CHANNEL: {config.get('display_name', 'Cosmic Curious')}
TONE: {config.get('tone', 'curious and surprising')}
SELECTED QUERIES:
{query_text or "(no query list supplied)"}
USED TOPICS:
{chr(10).join('- ' + str(x) for x in used_topics[-200:]) or "(none)"}
ALL-TIME USED SPECIES:
{chr(10).join('- ' + str(x) for x in used_species) or "(none)"}
""",
        "Generate diverse topics with unique species and traceable source prompts.",
        max_output_tokens=6000,
    )

    raw = result.get("topics", []) if isinstance(result, dict) else []
    output = []
    seen_topics = set()
    seen_species = _used_binomials(used_species)
    seen_common_names = _used_common_names(used_species)

    for item in raw:
        if not isinstance(item, dict):
            continue

        topic = _clean(item.get("topic"), 220)
        animal = _clean(item.get("animal"), 100)
        scientific = _clean(item.get("scientific_name"), 80)

        if (
            not topic
            or not animal
            or not re.fullmatch(
                r"[A-Z][a-z-]+\s+[a-z][a-z-]+",
                scientific,
            )
        ):
            continue

        topic_key = _norm(topic)
        species_key = _norm(scientific)
        common_key = _norm(animal)

        if (
            topic_key in seen_topics
            or species_key in seen_species
            or common_key in seen_common_names
        ):
            continue

        if queries:
            try:
                query_index = int(item.get("source_query_index"))
            except (TypeError, ValueError, OverflowError):
                continue

            if not 1 <= query_index <= len(queries):
                continue

            source = queries[query_index - 1]["source"]
        else:
            # Backward compatibility for the existing offline unit test.
            source = str(item.get("source", "")).casefold()
            if source not in {"direction", "random_discovery"}:
                source = "direction"

        seen_topics.add(topic_key)
        seen_species.add(species_key)
        seen_common_names.add(common_key)

        output.append({
            "topic": topic,
            "animal": animal,
            "scientific_name": scientific,
            "curiosity": _score(item.get("curiosity", 0)),
            "novelty": _score(item.get("novelty", 0)),
            "visual": _score(item.get("visual", 0)),
            "science_confidence": _score(
                item.get("science_confidence", 0)
            ),
            "reason": _clean(item.get("reason"), 180),
            "source": source,
        })

        if len(output) >= count:
            break

    if len(output) < 5:
        raise RuntimeError(
            "AI Topic Generation returned fewer than five valid topics "
            "after species, duplicate and source checks."
        )

    if queries:
        random_count = sum(
            item["source"] == "random_discovery"
            for item in output
        )
        required_random = math.ceil(len(output) / 3)
        if random_count < required_random:
            raise RuntimeError(
                "AI Topic Generation did not meet the one-third "
                f"random-discovery target ({random_count}/{len(output)})."
            )

    return output


def build_topic_candidates(
    config,
    signals,
    used_topics,
    used_species,
    winner_context,
    count=30,
):
    directions = search_directions(
        config,
        signals,
        used_topics,
        used_species,
        winner_context,
    )
    print(f"Topic Search: {len(directions)} directions found.")

    approved = topic_search_qa(
        directions,
        winner_context,
        used_topics,
        used_species,
    )
    print(
        f"Topic Search QA: evaluated all {len(directions)}; "
        f"{len(approved)} passed."
    )

    query_count = max(24, count)
    random_query_count = min(8, query_count // 3)

    generated_queries = generate_queries(
        approved,
        count=query_count,
        random_count=random_query_count,
        winner_context=winner_context,
    )

    random_generated = sum(
        item["source"] == "random_discovery"
        for item in generated_queries
    )
    print(
        f"AI Query Generation: {len(generated_queries)} prompts created, "
        f"{random_generated} random-discovery prompts."
    )

    queries = rank_queries(
        generated_queries,
        winner_context,
        used_topics,
        used_species,
        top_n=min(10, len(generated_queries)),
    )

    random_queries = sum(
        item["source"] == "random_discovery"
        for item in queries
    )
    print(
        f"AI Topic Query QA: {len(queries)} best prompts selected "
        f"({random_queries} random-discovery)."
    )

    candidates = generate_actual_topics(
        config,
        queries,
        used_topics,
        used_species,
        count,
    )

    random_candidates = sum(
        item["source"] == "random_discovery"
        for item in candidates
    )
    print(
        f"AI Topic Generation: {len(candidates)} concrete topics, "
        f"{random_candidates} random."
    )

    metadata = {
        "direction_count": len(directions),
        "approved_direction_count": len(approved),
        "generated_query_count": len(generated_queries),
        "query_count": len(queries),
        "random_query_count": random_queries,
        "selected_queries": queries,
        "candidate_count": len(candidates),
        "random_candidate_count": random_candidates,
        "selected_directions": approved,
    }

    return candidates, metadata
