Python

"""
topic_brain.py

Cosmic Curious V2 topic discovery engine.

Pipeline:
    candidate generation -> duplicate filtering -> scoring -> winner

Uses the centralized FreeInference client and fails safely.
"""

import json
import re

from src.freeinference_client import generate, is_available, TEXT_MODEL


def _text_model_available():
    return bool(is_available())


def _config_value(config, key, default):
    if not isinstance(config, dict):
        return default

    value = config.get(key, default)

    if value is None:
        return default

    return str(value).strip() or default


def _clean_lines(text):
    if not isinstance(text, str):
        return []

    lines = []

    for line in text.splitlines():
        line = re.sub(
            r"^\s*(?:\d+[\.\)\-]\s*|[-*•]\s*)",
            "",
            line,
        )
        line = line.strip().strip('"').strip("'").strip()

        if line:
            lines.append(line)

    return lines


def _topic_text(item):
    if isinstance(item, str):
        return item.strip()

    if isinstance(item, dict):
        return str(item.get("topic", "")).strip()

    return ""


def _topic_key(topic):
    return re.sub(r"\W+", " ", topic.casefold()).strip()


def _unique_topics(topics):
    result = []
    seen = set()

    for item in topics or []:
        topic = _topic_text(item)
        key = _topic_key(topic)

        if topic and key and key not in seen:
            seen.add(key)
            result.append(topic)

    return result


def _extract_json(text):
    """Extract a JSON array or object from a model response."""
    if not isinstance(text, str):
        raise ValueError("AI response was not text")

    cleaned = re.sub(
        r"^\s*```(?:json)?\s*",
        "",
        text.strip(),
        flags=re.I,
    )
    cleaned = re.sub(r"\s*```\s*$", "", cleaned)

    decoder = json.JSONDecoder()

    for index, character in enumerate(cleaned):
        if character not in "[{":
            continue

        try:
            result, _ = decoder.raw_decode(cleaned[index:])
            return result
        except json.JSONDecodeError:
            continue

    raise ValueError("No valid JSON found in AI response")


def _generate(prompt, max_tokens):
    """Use the project's centralized AI client."""
    if not _text_model_available():
        raise RuntimeError("Configured AI provider is unavailable")

    response = generate(
        prompt,
        model=TEXT_MODEL,
        max_output_tokens=max_tokens,
    )

    if not isinstance(response, str) or not response.strip():
        raise ValueError("AI provider returned an empty response")

    return response.strip()


def generate_candidates(config, existing_topics, count=30):
    """Generate original topics for the configured channel niche."""

    niche = _config_value(config, "niche", "general knowledge")
    display_name = _config_value(
        config, "display_name", "YouTube Channel"
    )
    tone = _config_value(
        config, "tone", "curious and informative"
    )

    count = max(1, min(int(count), 50))

    existing = "\n".join(
        f"- {topic}"
        for topic in _unique_topics(existing_topics)[-150:]
    )

    prompt = f"""
You are the head topic researcher for "{display_name}".

CHANNEL NICHE:
{niche}

CHANNEL STYLE:
{tone}

MISSION:
Generate exactly {count} original YouTube video topics
that fit this channel's configured niche.

Never assume a different niche. Every topic must belong
to the configured niche above.

REQUIREMENTS:

1. Create a strong curiosity gap.
2. Focus on one specific question or phenomenon.
3. Provide a surprising but defensible answer.
4. Have strong visual storytelling potential.
5. Be understandable to ordinary viewers.
6. Work as a 30-60 second Short.
7. Have potential to expand into long-form content.
8. Prefer fresh, specific subjects.
9. Avoid generic and repeatedly covered topics.
10. Make the actual answer more interesting than the hook.

ACCURACY:

- Do not invent facts or discoveries.
- Do not present speculation as established fact.
- Avoid misleading or exaggerated premises.
- Avoid outdated claims presented as current.
- Prefer modern evidence-based explanations.
- Reject topics whose hooks depend on false claims.

ANTI-CLICKBAIT:

Avoid unsupported phrases such as:
"Scientists are terrified",
"This changes everything",
"Nobody knows",
"Shocking discovery".

VISUAL STORYTELLING:

The subject itself should offer meaningful visuals.
Do not rely on generic background footage.

EDITORIAL STRUCTURE:

HOOK -> QUESTION -> BUILD CURIOSITY -> REVEAL -> CONSEQUENCE.

AVOID:

- Topics outside the configured niche.
- Basic facts everyone already knows.
- Generic listicles.
- Unsupported speculation.
- Misleading titles.
- Topics with no clear answer.
- Topics requiring excessive background explanation.

ALREADY COVERED:
{existing}

Return exactly {count} topics, one per line.
No numbering, explanations, markdown, or quotation marks.
"""

    response = _generate(
        prompt,
        max_tokens=max(2000, count * 80),
    )

    return _unique_topics(_clean_lines(response))[:count]


def score_candidates(config, candidates):
    """Score candidates using a fixed weighted editorial rubric."""

    candidates = _unique_topics(candidates)

    if not candidates:
        return []

    display_name = _config_value(
        config, "display_name", "YouTube Channel"
    )
    niche = _config_value(config, "niche", "general knowledge")

    topics = "\n".join(
        f"{index + 1}. {topic}"
        for index, topic in enumerate(candidates)
    )

    prompt = f"""
You are the senior editorial director of "{display_name}".

CHANNEL NICHE:
{niche}

Evaluate every candidate for this niche.
Do not assume another subject or niche.

CANDIDATES:
{topics}

Score every candidate from 1 to 10:

NOVELTY:
How fresh and uncommon is the idea?

CURIOSITY:
How strongly does it make viewers want the answer?

SCIENCE:
How meaningful is its factual, scientific, or subject-matter depth
within this niche?

VISUAL:
Can the actual subject be shown through meaningful visuals?

SHORTS:
Can it be explained clearly in 30-60 seconds?

LONGFORM:
Could it become a strong longer video?

ACCURACY:
Can it be explained reliably without misleading viewers?

SPECIFICITY:
Does it describe one concrete subject?

WEIGHTS:

novelty: 18%
curiosity: 22%
science: 14%
visual: 14%
shorts: 12%
longform: 7%
accuracy: 8%
specificity: 5%

Calculate the weighted average multiplied by 10.
Return the total on a 0-100 scale.

ACCURACY IS A HARD CONSTRAINT:

Penalize false, outdated, disputed, exaggerated,
or unsupported claims.

Do not reward a dramatic but misleading premise.
A hypothetical scenario is acceptable when its explanation
follows established evidence.

VISUAL QUALITY:

Reward meaningful visuals of the actual subject,
process, behavior, event, environment, or transformation.

Do not reward generic background footage.

EDITORIAL QUALITY:

Prefer topics that support:
HOOK -> QUESTION -> BUILD CURIOSITY -> REVEAL -> CONSEQUENCE.

Penalize generic facts, obvious answers, misleading titles,
unsupported claims, repeated topics, and weak visuals.

Return ONLY valid JSON: an array of objects.

Each object must contain:
"topic", "novelty", "curiosity", "science", "visual",
"shorts", "longform", "accuracy", "specificity",
"total", and "reason".

All eight dimension scores must be numbers from 1 to 10.
Total must be a number from 0 to 100.
Reason must be a short explanation.

Do not include markdown or text outside the JSON array.
"""

    response = _generate(
        prompt,
        max_tokens=max(2500, len(candidates) * 180),
    )

    parsed = _extract_json(response)

    if isinstance(parsed, dict):
        parsed = parsed.get(
            "candidates",
            parsed.get("results", []),
        )

    if not isinstance(parsed, list):
        raise ValueError("Scoring response must be a JSON array")

    weights = {
        "novelty": 0.18,
        "curiosity": 0.22,
        "science": 0.14,
        "visual": 0.14,
        "shorts": 0.12,
        "longform": 0.07,
        "accuracy": 0.08,
        "specificity": 0.05,
    }

    allowed = {
        _topic_key(topic)
        for topic in candidates
    }

    scored = []
    seen = set()

    for item in parsed:
        if not isinstance(item, dict):
            continue

        topic = _topic_text(item)
        key = _topic_key(topic)

        if not key or key not in allowed or key in seen:
            continue

        seen.add(key)

        scores = {}

        for dimension in weights:
            try:
                value = float(item.get(dimension, 0))
            except (TypeError, ValueError):
                value = 0

            if not 1 <= value <= 10:
                value = 0

            scores[dimension] = value

        # Reject incomplete scores and weak accuracy.
        if any(value == 0 for value in scores.values()):
            continue

        if scores["accuracy"] < 6:
            continue

        total = sum(
            scores[key] * weight
            for key, weight in weights.items()
        ) * 10

        scored.append({
            "topic": topic,
            **scores,
            "total": round(total, 1),
            "reason": str(item.get("reason", "")).strip(),
        })

    return scored


def choose_winner(config, candidates):
    """
    Select the highest-scoring topic.

    Returns a topic string to preserve the original caller contract.
    """

    if not candidates:
        return None

    scored = score_candidates(config, candidates)

    if not scored:
        print("WARNING: No candidates passed editorial scoring.")
        return None

    scored.sort(
        key=lambda item: (
            item["total"],
            item["accuracy"],
            item["curiosity"],
        ),
        reverse=True,
    )

    print("\n=== TOPIC BRAIN — TOP 5 ===")

    for index, item in enumerate(scored[:5], start=1):
        print(
            f"{index}. {item['total']}/100  "
            f"{item['topic']}"
        )

    winner = scored[0]

    print(f"\nWINNER: {winner['topic']}")
    print(f"Score: {winner['total']}/100")

    if winner["reason"]:
        print(f"Reason: {winner['reason']}")

    return winner["topic"]


def discover_topic(config, existing_topics):
    """
    Main safe entry point.

    Returns:
        topic string, or None on failure.
    """

    try:
        candidates = generate_candidates(
            config=config,
            existing_topics=existing_topics or [],
            count=30,
        )

        if not candidates:
            print("WARNING: Topic Brain generated no candidates.")
            return None

        print(
            f"Topic Brain: generated {len(candidates)} candidates"
        )

        return choose_winner(config, candidates)

    except Exception as error:
        print(
            f"WARNING: Topic Brain failed ({error}); "
            "falling back to existing topic system."
        )
        return None
