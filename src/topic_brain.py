Python
"""
topic_brain.py

Cosmic Curious V2 topic discovery engine.

Pipeline:
    candidate generation -> duplicate filtering -> scoring -> winner

Uses the centralized FreeInference client and fails safely so the
existing topic pipeline can continue when AI generation is unavailable.
"""

import json
import re
from pathlib import Path

from src.freeinference_client import generate, is_available, TEXT_MODEL


ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = ROOT / "state"


def _text_model_available():
    """Return True when the configured text provider is available."""
    return is_available()


def _clean_lines(text):
    """Remove numbering, bullets, quotes, and empty lines."""
    lines = []

    for line in (text or "").splitlines():
        line = re.sub(r"^\s*(?:\d+[\.\)\-]\s*|[-*•]\s*)", "", line)
        line = line.strip().strip('"').strip("'").strip()

        if line:
            lines.append(line)

    return lines


def _config_value(config, key, default):
    """Safely read a configuration value."""
    if not isinstance(config, dict):
        return default

    value = config.get(key, default)

    if value is None:
        return default

    return str(value)


def _extract_json(text):
    """Extract JSON from a model response, including fenced responses."""
    if not isinstance(text, str):
        raise ValueError("Model response was not text")

    cleaned = re.sub(r"^\s*```(?:json)?\s*", "", text.strip(), flags=re.I)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned)

    start_array = cleaned.find("[")
    start_object = cleaned.find("{")
    starts = [p for p in (start_array, start_object) if p >= 0]

    if not starts:
        raise ValueError("No JSON found in model response")

    start = min(starts)
    end = max(cleaned.rfind("]"), cleaned.rfind("}"))

    if end < start:
        raise ValueError("Incomplete JSON in model response")

    return json.loads(cleaned[start:end + 1])


def _topic_text(item):
    """Normalize a topic item into text."""
    if isinstance(item, str):
        return item.strip()

    if isinstance(item, dict):
        return str(item.get("topic", "")).strip()

    return ""


def _unique_topics(topics):
    """Remove duplicate topic strings while preserving order."""
    result = []
    seen = set()

    for item in topics:
        topic = _topic_text(item)
        key = re.sub(r"\W+", " ", topic.casefold()).strip()

        if topic and key and key not in seen:
            seen.add(key)
            result.append(topic)

    return result


def generate_candidates(config, existing_topics, count=30):
    """
    Generate original video topic candidates for the configured niche.
    """
    if not _text_model_available():
        raise RuntimeError("Configured AI API key is not set")

    niche = _config_value(config, "niche", "general knowledge")
    display_name = _config_value(config, "display_name", "YouTube Channel")
    tone = _config_value(config, "tone", "curious and informative")

    existing = "\n".join(
        f"- {_topic_text(topic)}"
        for topic in (existing_topics or [])[-150:]
        if _topic_text(topic)
    )

    prompt = f"""
You are the head topic researcher for "{display_name}".

CHANNEL NICHE:
{niche}

CHANNEL STYLE:
{tone}

Generate exactly {count} original YouTube video topics for this channel.

Every topic MUST fit the configured niche. Do not assume the channel is
about space, animals, wildlife, or another subject unless that subject
is explicitly part of the configured niche.

TOPIC REQUIREMENTS:

1. Create a strong curiosity gap.
2. Focus on one clear question, event, discovery, or phenomenon.
3. Offer a surprising but factually defensible answer.
4. Have strong visual storytelling potential relevant to the niche.
5. Be understandable to an ordinary viewer.
6. Be suitable for a 30-60 second Short.
7. Have potential to expand into a long-form video.
8. Prefer specific subjects over broad categories.
9. Prefer fresh ideas over heavily repeated topics.
10. Make the actual answer as interesting as the hook.

PRIORITIZE:

- Unusual real-world phenomena within the configured niche.
- Surprising discoveries and explanations.
- Unexpected consequences.
- Unusual properties, behaviors, or events.
- Interesting comparisons and transformations.
- Questions with a clear, satisfying answer.
- Subjects that can be shown through relevant visuals.

ACCURACY:

- Do not invent facts or discoveries.
- Do not present speculation as established fact.
- Do not present outdated claims as current.
- Do not present disputed interpretations as settled facts.
- Do not exaggerate a phenomenon.
- Do not use a misleading premise.
- Prefer modern, evidence-based explanations.

ANTI-CLICKBAIT:

Avoid phrases such as "Scientists are terrified", "This changes
everything", "What they don't want you to know", "Nobody knows", and
"Shocking discovery" unless the statement is genuinely supported.

AVOID:

- Generic educational questions.
- Basic facts everyone already knows.
- Listicles such as "10 facts about..."
- Repeated or overused topics.
- Unsupported speculation.
- Topics with no clear answer.
- Topics requiring excessive background explanation.
- Topics outside the configured niche.
- Titles more interesting than the actual subject.

ALREADY COVERED TOPICS:
{existing}

FINAL TEST:

For each idea, ask:
1. Would a viewer interested in this niche stop scrolling?
2. Can the answer be explained accurately?
3. Can the subject be shown through useful visuals?
4. Is the topic specific enough for a focused video?

Return exactly {count} ideas, one topic per line.
No numbering, explanations, markdown, or quotation marks.
"""

    response = generate(
        prompt,
        model=TEXT_MODEL,
        max_output_tokens=max(2000, count * 80),
    )

    candidates = _clean_lines(response)
    candidates = _unique_topics(candidates)

    return candidates[:count]


def score_candidates(config, candidates):
    """
    Score candidates with a consistent editorial rubric.

    Score dimensions are 1-10:
        novelty, curiosity, science, visual, shorts, longform,
        accuracy, specificity.

    The weighted total is normalized to 100.
    """
    if not _text_model_available():
        raise RuntimeError("Configured AI API key is not set")

    candidates = _unique_topics(candidates or [])

    if not candidates:
        return []

    niche = _config_value(config, "niche", "general knowledge")
    display_name = _config_value(config, "display_name", "YouTube Channel")

    topics = "\n".join(
        f"{index + 1}. {topic}"
        for index, topic in enumerate(candidates)
    )

    prompt = f"""
You are the senior editorial director of "{display_name}".

CHANNEL NICHE:
{niche}

Evaluate the following candidate topics for this niche. Do not assume
the channel is specifically about animals, wildlife, space, or any
other subject unless the configured niche says so.

CANDIDATES:
{topics}

Score every candidate from 1 to 10 on these dimensions:

NOVELTY:
How fresh and uncommon is the idea?

CURIOSITY:
How strongly does the topic make viewers want the answer?

SCIENCE:
How meaningful and interesting is the factual, scientific, or
subject-matter explanation? Judge this in the context of the niche.

VISUAL:
Can the topic be shown with compelling visuals relevant to the niche?

SHORTS:
Can it be explained clearly in 30-60 seconds?

LONGFORM:
Could it become a strong longer video?

ACCURACY:
Can it be explained without misleading viewers or inventing facts?

SPECIFICITY:
Does it describe one concrete subject rather than a broad category?

WEIGHTS:
novelty 18%
curiosity 22%
science 14%
visual 14%
shorts 12%
longform 7%
accuracy 8%
specificity 5%

Calculate total as the weighted average of the eight 1-10 scores,
multiplied by 10, and round to one decimal place.

ACCURACY IS A HARD CONSTRAINT:

Do not give a high score to a dramatic topic whose premise is false,
outdated, disputed, exaggerated, or unsupported.

Do not present speculation as fact. Do not present an old claim as
current if later evidence revised it. A hypothetical scenario is
acceptable when its explanation follows established evidence.

A topic with high curiosity but poor accuracy must lose to a less
dramatic topic that can be explained reliably.

VISUAL STORYTELLING:

Reward topics where the subject itself provides meaningful visuals,
such as a process, transformation, behavior, comparison, event,
environment, or other relevant visual evidence.

Do not give a high visual score merely because generic footage could
play in the background.

EDITORIAL QUALITY:

Prefer one clean reveal that can be structured as:
HOOK -> QUESTION -> BUILD CURIOSITY -> REVEAL -> CONSEQUENCE.

Penalize generic facts, obvious answers, vague concepts, excessive
setup, weak visuals, repeated topics, misleading titles, unsupported
claims, and topics outside the configured niche.

A scientific or factual reversal may receive a novelty bonus when
better evidence genuinely changed an earlier understanding. Do not
invent a reversal.

Return ONLY valid JSON: an array of objects. Each object must contain:
"topic", "novelty", "curiosity", "science", "visual", "shorts",
"longform", "accuracy", "specificity", "total", and "reason".

All eight dimension scores must be numbers from 1 to 10.
"total" must be a number from 0 to 100.
"reason" must be a short explanation.
Do not include markdown fences or text outside the JSON array.
"""

    response = generate(
        prompt,
        model=TEXT_MODEL,
        max_output_tokens=max(2500, len(candidates) * 180),
    )

    parsed = _extract_json(response)

    if isinstance(parsed, dict):
        parsed = parsed.get("candidates", parsed.get("results", []))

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

    scored = []

    for item in parsed:
        if not isinstance(item, dict):
            continue

        topic = _topic_text(item)

        if not topic:
            continue

        scores = {}

        for key in weights:
            try:
                value = float(item.get(key, 0))
            except (TypeError, ValueError):
                value = 0

            scores[key] = max(0.0, min(10.0, value))

        calculated_total = sum(
            scores[key] * weight
            for key, weight in weights.items()
        ) * 10

        # Recalculate locally so the model cannot change the weighting.
        item["topic"] = topic
        item.update(scores)
        item["total"] = round(calculated_total, 1)
        item["reason"] = str(item.get("reason", "")).strip()

        scored.append(item)

    return scored


def choose_winner(config, candidates):
    """
    Select and return the highest-scoring candidate.
    """
    if not candidates:
        return None

    scored = score_candidates(config, candidates)

    if not scored:
        return None

    scored.sort(
        key=lambda item: (
            float(item.get("total", 0)),
            float(item.get("accuracy", 0)),
            float(item.get("curiosity", 0)),
        ),
        reverse=True,
    )

    print("\nTOPIC BRAIN — TOP 5")

    for index, item in enumerate(scored[:5], start=1):
        print(
            f"{index}. {item['topic']} "
            f"(score: {item['total']}/100)"
        )

    winner = scored[0]

    print("\nSELECTED TOPIC:")
    print(winner["topic"])
    print(f"Score: {winner['total']}/100")

    if winner.get("reason"):
        print(f"Reason: {winner['reason']}")

    return winner


def discover_topic(config, existing_topics):
    """
    Generate candidates and return the selected winning topic.

    Returns None on failure so the existing topic system can take over.
    """
    try:
        candidates = generate_candidates(
            config=config,
            existing_topics=existing_topics or [],
            count=30,
        )

        candidates = _unique_topics(candidates)

        if not candidates:
            print("WARNING: Topic Brain generated no candidates.")
            return None

        winner = choose_winner(config, candidates)

        return winner

    except Exception as e:
        print(
            f"WARNING: Topic Brain failed ({e}); "
            "falling back to existing topic system."
        )

        return None
