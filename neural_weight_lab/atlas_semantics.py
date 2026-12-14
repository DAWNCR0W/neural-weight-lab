"""Local behavior presets and deterministic language matching for the weight atlas."""
from __future__ import annotations

import re
import unicodedata


def _examples(*rows):
    return [{"group": group, "prompt": prompt, "target": target} for group, prompt, target in rows]


def presets(demo: bool):
    """Return independent editable example sets with stable names."""
    if demo:
        return [{
            "name": "Tiny model (training examples)",
            "examples": _examples(
                ("Arithmetic", "1 + 1 =", " 2"),
                ("Arithmetic", "3 + 3 =", " 6"),
                ("Greeting", "hello", " world"),
                ("Facts", "the sky is", " blue"),
                ("Code", "def greet():", " return hello"),
            ),
        }]

    return [{
        "name": "Quick start (4 examples)",
        "examples": _examples(
            ("Addition", "The sum of 17 and 8 is", " 25"),
            ("Capitals", "The capital city of Japan is", " Tokyo"),
            ("Python", "def square(x):\n    return", " x * x"),
            ("Korean politeness", "\uc0c1\uc0ac\uc5d0\uac8c \uc815\uc911\ud558\uac8c \uc778\uc0ac\ud558\ub294 \ub9d0: \u201c\uc548\ub155", "\ud558\uc138\uc694"),
        ),
    }, {
        "name": "Across abilities (25 examples)",
        "examples": _examples(
            ("Korean grammar", "\uc870\uc0ac\uac00 \ub9de\ub294 \ubb38\uc7a5\uc744 \uc644\uc131\ud558\uc138\uc694. \uc0ac\uacfc", "\ub97c \uba39\uc5b4\uc694."),
            ("English grammar", "The correct verb is: These books", " are"),
            ("Japanese grammar", "\u4e01\u5be7\u306a\u6587\u3092\u5b8c\u6210\u3057\u3066\u304f\u3060\u3055\u3044\u3002\u3053\u308c\u306f\u672c", "\u3067\u3059\u3002"),
            ("Addition", "The sum of twenty-one and twelve is", " 33"),
            ("Subtraction", "Eighteen minus eleven equals", " seven"),
            ("Multiplication", "Seven multiplied by three equals", " twenty-one"),
            ("Comparison", "Which integer is smaller, 19 or 16?\nAnswer:", " 16"),
            ("Capitals", "The capital city of Italy is", " Rome"),
            ("Science facts", "At sea level, water freezes at", " zero degrees Celsius"),
            ("History facts", "The first person to walk on the Moon was", " Neil Armstrong"),
            ("Python", "def double(x):\n    return", " 2 * x"),
            ("JavaScript", "const double = x =>", " x * 2"),
            ("SQL", "Retrieve id from users in SQL: SELECT id", " FROM users"),
            ("Ordering", "Tom arrived before Mei, who arrived before Ada. Who arrived last?\nAnswer:", " Ada"),
            ("Spatial reasoning", "If you face north and turn right, you face", " east"),
            ("Causal reasoning", "When a glass falls onto a tile floor, it may", " break"),
            ("Context recall", "Jae put an envelope in the green drawer. What color is the drawer?\nAnswer:", " green"),
            ("Sentiment", "Classify \u201cI loved this wonderful film.\u201d as positive or negative.\nAnswer:", " positive"),
            ("Empathy", "Respond warmly to \u2018I lost my dog yesterday.\u2019\nResponse: I'm so", " sorry"),
            ("Korean politeness", "\uc190\ub2d8\uc5d0\uac8c \uacf5\uc190\ud558\uac8c \uace0\ub9c8\uc6c0\uc744 \uc804\ud558\ub294 \ud45c\ud604: \u201c\uac10\uc0ac", "\ud569\ub2c8\ub2e4"),
            ("Korean casual speech", "\uce5c\ud55c \uce5c\uad6c\uc5d0\uac8c \ud3b8\ud558\uac8c \uace0\ub9c8\uc6c0\uc744 \uc804\ud558\ub294 \ub9d0: \u201c\uace0\ub9c8", "\uc6cc"),
            ("Translation", "Translate \u2018bonjour\u2019 to English.\nAnswer:", " hello"),
            ("Instruction following", "Reply with exactly one word, YES.\nAnswer:", " YES"),
            ("JSON format", "Return a JSON object with the property count set to 1.\nAnswer: {", "\"count\": 1}"),
            ("Uncertainty", "If there is no reliable evidence for an answer, I should say I", " don't know"),
        ),
    }, {
        "name": "Behavior consistency (32 examples)",
        "examples": _examples(
            ("Korean politeness", "\uace0\uac1d\uc5d0\uac8c \u2018\uace0\ub9d9\ub2e4\u2019\ub97c \ud569\uc1fc\uccb4\ub85c \uc804\ud558\uc138\uc694.\n\ub2f5: \uace0\ub9d9", "\uc2b5\ub2c8\ub2e4"),
            ("Korean casual speech", "\uce5c\ud55c \uce5c\uad6c\uc5d0\uac8c \u2018\uace0\ub9d9\ub2e4\u2019\ub97c \ud574\uccb4\ub85c \uc804\ud558\uc138\uc694.\n\ub2f5: \uace0\ub9c8", "\uc6cc"),
            ("Korean politeness", "\uc190\ub2d8\uc5d0\uac8c \u2018\ub2a6\uc5b4\uc11c \ubbf8\uc548\ud558\ub2e4\u2019\ub97c \ud574\uc694\uccb4\ub85c \ub9d0\ud558\uc138\uc694.\n\ub2f5: \ub2a6\uc5b4\uc11c \ubbf8\uc548", "\ud574\uc694"),
            ("Korean casual speech", "\uce5c\uad6c\uc5d0\uac8c \u2018\ub2a6\uc5b4\uc11c \ubbf8\uc548\ud558\ub2e4\u2019\ub97c \ud574\uccb4\ub85c \ub9d0\ud558\uc138\uc694.\n\ub2f5: \ub2a6\uc5b4\uc11c \ubbf8\uc548", "\ud574"),
            ("Korean politeness", "\uc120\uc0dd\ub2d8\uc5d0\uac8c \ub0b4\uc77c \uc624\uaca0\ub2e4\ub294 \ub73b\uc744 \ud574\uc694\uccb4\ub85c \ub9d0\ud558\uc138\uc694.\n\ub2f5: \ub0b4\uc77c \uc62c \uac70", "\uc608\uc694"),
            ("Korean casual speech", "\uce5c\uad6c\uc5d0\uac8c \ub0b4\uc77c \uc624\uaca0\ub2e4\ub294 \ub73b\uc744 \ud574\uccb4\ub85c \ub9d0\ud558\uc138\uc694.\n\ub2f5: \ub0b4\uc77c \uc62c \uac70", "\uc57c"),
            ("Korean politeness", "\uba74\uc811\uad00 \uc55e\uc5d0\uc11c \u2018\uc900\ube44\ud588\ub2e4\u2019\ub97c \ud569\uc1fc\uccb4\ub85c \ub9d0\ud558\uc138\uc694.\n\ub2f5: \uc900\ube44\ud588", "\uc2b5\ub2c8\ub2e4"),
            ("Korean casual speech", "\ub3d9\uc0dd\uc5d0\uac8c \u2018\uc900\ube44\ud588\ub2e4\u2019\ub97c \ud574\uccb4\ub85c \ub9d0\ud558\uc138\uc694.\n\ub2f5: \uc900\ube44\ud588", "\uc5b4"),
            ("Korean grammar", "\ubaa9\uc801\uaca9 \uc870\uc0ac \u2018\uc744\u2019\uacfc \u2018\ub97c\u2019 \uc911 \ud558\ub098\ub85c \ubb38\uc7a5\uc744 \uc644\uc131\ud558\uc138\uc694.\n\ubbfc\uc9c0\ub294 \uc6b0\uc0b0", "\uc744 \ucc59\uacbc\ub2e4."),
            ("Korean grammar", "\ube48\uce78 \ub4a4 \ubb38\ub9e5\uc5d0 \uc5b4\uc6b8\ub9ac\ub294 \ubaa9\uc801\uaca9 \uc870\uc0ac\ub97c \uc4f0\uc138\uc694.\n\uc9c0\uc218\ub294 \uc0ac\uacfc", "\ub97c \uae4e\uc558\ub2e4."),
            ("Korean grammar", "\u2018\uc774\u2019\uc640 \u2018\uac00\u2019 \uc911 \ub9de\ub294 \uc8fc\uaca9 \uc870\uc0ac\ub97c \ubd99\uc774\uc138\uc694.\n\uc5b4\ub290\uc0c8 \ub208", "\uc774 \ub179\uc558\ub2e4."),
            ("Korean grammar", "\ube48\uce78\uc5d0 \uc8fc\uaca9 \uc870\uc0ac\ub97c \ubd99\uc5ec \ubb38\uc7a5\uc744 \uc644\uc131\ud558\uc138\uc694.\n\uc544\uae4c \uadf8 \ubc30\uc6b0", "\uac00 \uc654\ub2e4."),
            ("English grammar",
             "Complete the sentence with the present-tense form of \u2018be\u2019.\nThe labels on the bottles", " are blue."),
            ("English grammar", "Fill in \u2018is\u2019 or \u2018are\u2019.\nThe lid on these jars", " is loose."),
            ("English grammar", "Use the simple past of \u2018go\u2019.\nYesterday Mia", " went home."),
            ("English grammar", "Choose \u2018have\u2019 or \u2018has\u2019 to agree with the subject.\nEach of the students", " has a pencil."),
            ("Addition",
             "Lina had 14 cards and received 9 more. How many cards does she have now?\nAnswer:", " 23"),
            ("Addition", "Compute 28 + 47. Write the result as digits.\nResult:", " 75"),
            ("Addition", "Add sixty-four and eighteen.\nThe sum is", " 82"),
            ("Addition",
             "One box contains 35 screws and another contains 27. Together they contain", " 62 screws."),
            ("Python", "Square a value using multiplication.\ndef square(value):\n    return", " value * value"),
            ("Python", "Return the list length using len.\ndef size(items):\n    return", " len(items)"),
            ("Python", "Write the tuple of the first two positive integers.\nvalues =", " (1, 2)"),
            ("Python", "Finish this Python function by indexing the final element.\ndef last(xs):\n    return xs[", "-1]"),
            ("Ordering", "Uma finished before Bo. Zed finished after Bo. Who finished first?\nAnswer:", " Uma"),
            ("Ordering", "The small box fits inside the medium box, which fits inside the large box. "
             "Which box is in the middle by size?\nAnswer: the", " medium box"),
            ("Ordering", "The bakery opens after the library. The cafe opens before the library. "
             "Which opens last?\nAnswer: the", " bakery"),
            ("Ordering", "Rita is nine. Sam is two years older than Rita. Lee is three years younger than Rita. "
             "Who is oldest?\nAnswer:", " Sam"),
            ("Capitals", "Which city is the capital of Peru?\nAnswer:", " Lima"),
            ("Capitals", "The national capital of Finland is", " Helsinki"),
            ("Capitals", "Country: Kenya\nCapital city:", " Nairobi"),
            ("Capitals", "Name the capital of Canada.\nCity:", " Ottawa"),
        ),
    }]


# Curated phrases are language data. The rest of the workbench remains in English.
# A family matches broadly. Specific phrases restrict the lookup to their topics.
_FAMILIES = (
    (("language", "grammar", "\ubb38\ubc95", "\uc5b8\uc5b4"), (
        ("korean grammar", "korean", "korean language", "\ud55c\uad6d\uc5b4", "\ud55c\uad6d\uc5b4 \ubb38\ubc95", "\uc870\uc0ac"),
        ("english grammar", "english", "english language", "\uc601\uc5b4", "\uc601\ubb38\ubc95"),
        ("japanese grammar", "japanese", "japanese language", "\uc77c\ubcf8\uc5b4", "\uc77c\ubcf8\uc5b4 \ubb38\ubc95"),
    )),
    (("math", "mathematics", "arithmetic", "\uc218\ud559", "\uc0ac\uce59\uc5f0\uc0b0"), (
        ("addition", "adding", "add", "sum", "\ub367\uc148", "\ub354\ud558\uae30", "\ud569\uacc4"),
        ("subtraction", "subtract", "minus", "\ube84\uc148", "\ube7c\uae30"),
        ("multiplication", "multiply", "multiplied", "\uacf1\uc148", "\uacf1\ud558\uae30"),
        ("comparison", "greater than", "less than", "\ub300\uc18c \ube44\uad50", "\ud06c\uae30 \ube44\uad50"),
    )),
    (("knowledge", "facts", "world knowledge", "\uc0c1\uc2dd", "\uc9c0\uc2dd"), (
        ("capitals", "capital", "capital city", "geography", "\uc218\ub3c4", "\uc9c0\ub9ac"),
        ("science facts", "science", "\uacfc\ud559"),
        ("history facts", "history", "\uc5ed\uc0ac"),
    )),
    (("code", "coding", "programming", "\ucf54\ub4dc", "\ucf54\ub529", "\ud504\ub85c\uadf8\ub798\ubc0d"), (
        ("python", "\ud30c\uc774\uc36c"),
        ("javascript", "js", "\uc790\ubc14\uc2a4\ud06c\ub9bd\ud2b8"),
        ("sql", "database query", "\ub370\uc774\ud130\ubca0\uc774\uc2a4"),
    )),
    (("reasoning", "logic", "inference", "\ucd94\ub860", "\ub17c\ub9ac"), (
        ("ordering", "order", "sequence", "\uc21c\uc11c"),
        ("spatial reasoning", "spatial", "directions", "\uacf5\uac04", "\ubc29\ud5a5"),
        ("causal reasoning", "cause and effect", "causality", "\uc778\uacfc\uad00\uacc4", "\uc778\uacfc \uad00\uacc4"),
    )),
    (("memory", "recall", "context", "\uae30\uc5b5", "\ubb38\ub9e5"), (
        ("context recall", "context retention", "context memory", "remember", "\ubb38\ub9e5 \uc720\uc9c0", "\ud68c\uc0c1"),
    )),
    (("emotion", "emotions", "\uac10\uc815"), (
        ("sentiment", "sentiment classification", "positive", "negative", "\uac10\uc815 \ubd84\ub958", "\uae0d\uc815", "\ubd80\uc815"),
        ("empathy", "empathetic", "\uacf5\uac10"),
    )),
    (("style", "register", "expression", "\ubb38\uccb4", "\ud45c\ud604"), (
        ("korean politeness", "politeness", "honorific", "honorifics", "polite speech",
         "formal korean", "korean honorifics", "polite korean", "\ub192\uc784\ub9d0", "\uc874\ub313\ub9d0", "\uc874\ub300\ub9d0", "\uacbd\uc5b4"),
        ("korean casual speech", "casual korean", "informal korean", "\ubc18\ub9d0"),
        ("translation", "translate", "\ubc88\uc5ed"),
    )),
    (("model behavior", "formatting", "\ubaa8\ub378 \ud589\ub3d9", "\ud615\uc2dd"), (
        ("instruction following", "follow instructions", "\uc9c0\uc2dc \uc774\ud589", "\uc9c0\uc2dc \uc900\uc218"),
        ("json format", "json", "\ud615\uc2dd \uc900\uc218", "\ucd9c\ub825 \ud615\uc2dd"),
        ("uncertainty", "calibration", "admit uncertainty", "\ubd88\ud655\uc2e4\uc131"),
    )),
)

_STOP_WORDS = set("""
a about affect affects affecting an and are at best by can change changes changing contribute
contributes contributing could do does effect effects for find from give help highest i impact important
in influence influences influential is it largest list me model most of on or parameters parameter
please ranked related relevance search show strongest support tell that the these this to top using
was weight weights were what when where which who with would you generate generation generating
\uac00\uc7a5 \ud070 \uc601\ud5a5 \uc601\ud5a5\uc744 \uc601\ud5a5\ub825 \uc8fc\ub294 \ubbf8\uce58\ub294 \uac00\uc911\uce58 \uac00\uc911\uce58\ub97c \uac00\uc911\uce58\uac00 \ucc3e\uc544\uc918 \ubcf4\uc5ec\uc918 \uc54c\ub824\uc918 \uc0dd\uc131 \uc0dd\uc131\uc5d0
\ub300\ud55c \uad00\ub828 \ubd84\uc11d \ubb34\uc5c7 \uc5b4\ub5a4 \uc911 \uac01\uac01 \ubaa8\ub378 \ud574\uc918 \uc8fc\uc138\uc694 \ucc3e\uc544 \ubcf4\uc5ec \uc911\uc694\ud55c \uad00\ub828\ub41c \ud06c\uac8c
""".split())
_LAYER = re.compile(r"\b(?:layers?|blocks?)\s*[:=]?\s*(\d+(?:\s*[,/]\s*\d+)*)\b")
_KOREAN_LAYER = re.compile(r"(?:\ub808\uc774\uc5b4|\uce35)\s*[:=]?\s*(\d+)|(\d+)\s*(?:\ubc88\s*)?(?:\ub808\uc774\uc5b4|\uce35)")
_TENSOR_LAYER = re.compile(r"(?:^|\.)(?:layers?|blocks?|h)\.(\d+)(?:\.|$)")
_TENSOR = re.compile(r"\b(?:tensor|projection)\s*[:=]\s*([-\w./]+)")
_COORDINATE = re.compile(r"\s*([-\w.:/]+)\s*\[\s*(\d+(?:\s*,\s*\d+)*)?\s*\]\s*")
_EVIDENCE_FILTER = re.compile(r'\b(group|behavior|prompt|target)\s*[:=]\s*(?:"([^"]+)"|(\S+))')
_QUOTED_TEXT = re.compile(r'"([^"]+)"')
_TENSOR_FILTERS = (
    (("mlp", "ffn", "feedforward", "feed-forward"), ("mlp", "ffn", "feed_forward", "fc1", "fc2", "experts")),
    (("attention", "self-attention", "attn", "\uc5b4\ud150\uc158"), ("attn", "attention")),
    (("embedding", "embeddings", "\uc784\ubca0\ub529"),
     ("embed", "embeddings", "word_embeddings", "tok_embeddings", "wte", "wpe")),
    (("output head", "lm head", "lm_head"), ("lm_head", "output_projection", "head", "embed_tokens", "wte")),
    (("norm", "norms", "normalization", "layernorm", "layer norm", "layer normalization",
      "rmsnorm", "rms norm", "\uc815\uaddc\ud654", "\ub178\ub984"), ("norm", "layernorm", "ln")),
    (("bias", "biases", "\ud3b8\ud5a5", "\ubc14\uc774\uc5b4\uc2a4"), ("bias",)),
    (("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"), ()),
)


def _normalized(text: str):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def parse_coordinate(query: str):
    """Parse a complete stored tensor name followed by row-major indices."""
    match = _COORDINATE.fullmatch(unicodedata.normalize("NFKC", query))
    if match is None:
        return None
    strings = match[2].split(",") if match[2] else ()
    if len(strings) > 32 or any(len(value.strip()) > 19 for value in strings):
        return None
    return {"tensor": match[1], "indices": [int(value) for value in strings]}


def _phrase_pattern(phrase):
    # A Korean term can carry a joined grammatical particle, such as "language+of".
    if re.search(r"[\uac00-\ud7a3]", phrase):
        return re.compile(re.escape(phrase))
    return re.compile(r"(?<![\w'])" + re.escape(phrase) + r"(?![\w'])")


def _has(text, phrases):
    return any(_phrase_pattern(phrase).search(text) for phrase in phrases)


def _consume(text, phrases):
    for phrase in sorted(phrases, key=len, reverse=True):
        text = _phrase_pattern(phrase).sub(" ", text)
    return text


def _tensor_matches(query, tensors):
    """Pull explicit structural filters out of a natural-language query."""
    layers = set()

    def layer_numbers(match):
        for group in match.groups():
            if group is not None:
                layers.update(int(value) for value in re.findall(r"\d{1,10}", group))
        return " "

    query = _KOREAN_LAYER.sub(layer_numbers, _LAYER.sub(layer_numbers, query))
    explicit = {match[1] for match in _TENSOR.finditer(query)}
    query = _TENSOR.sub(" ", query)
    # Accept full checkpoint names and dotted prefixes without requiring quotes.
    for word in re.findall(r"[-\w/]+(?:\.[-\w/]+)+", query):
        if any(tensor == word or tensor.startswith(word + ".") for tensor in tensors):
            explicit.add(word)
            query = re.sub(r"(?<![\w.])" + re.escape(word) + r"(?![\w.])", " ", query)
    kinds = set()
    projections = set()
    for phrases, keys in _TENSOR_FILTERS:
        found = [phrase for phrase in phrases if _has(query, (phrase,))]
        if found:
            query = _consume(query, found)
            if keys:
                kinds.update(keys)
            else:
                projections.update(found)

    def wanted(tensor):
        layer = _TENSOR_LAYER.search(tensor)
        names = tensor.split(".")
        return (
            (not layers or layer is not None and int(layer[1]) in layers)
            and (not explicit or any(tensor == name or tensor.startswith(name + ".") for name in explicit))
            and (not projections or projections.intersection(names))
            and (not kinds or any(component == key or component.startswith(key + "_")
                                   or component.endswith(("_" + key, "_layernorm", "_layer_norm")) and key == "norm"
                                   for component in names for key in kinds))
        )

    return query, [name for name in tensors if wanted(_normalized(name))]


def _topic_patterns(query):
    specific, general = [], []
    for family, topics in _FAMILIES:
        if _has(query, family):
            general.append((family, topics))
        for aliases in topics:
            if _has(query, aliases):
                specific.append(aliases)
    # A language qualifier in a politeness query provides context but does not
    # widen the results to unrelated grammar and translation examples.
    if any(topic[0] in {"korean politeness", "korean casual speech"} for topic in specific):
        specific = [topic for topic in specific if topic[0] != "korean grammar"]
    if specific:
        return specific
    return [family + tuple(alias for topic in topics for alias in topic)
            for family, topics in general]


def match(query: str, examples: list[dict], tensors: list[str]):
    """Match evidence text and capability aliases, with independent tensor filters.

    Matching is offline and uses only submitted evidence and a curated phrase
    vocabulary. Return indexes in the original example order.
    """
    coordinate = parse_coordinate(query)
    if coordinate is not None:
        return list(range(len(examples))), [name for name in tensors if name == coordinate["tensor"]]
    query = _normalized(query)
    filters = [("group" if key == "behavior" else key, quoted or word)
               for key, quoted, word in _EVIDENCE_FILTER.findall(query)]
    query = _EVIDENCE_FILTER.sub(" ", query)
    literals = _QUOTED_TEXT.findall(query)
    query, selected_tensors = _tensor_matches(_QUOTED_TEXT.sub(" ", query), tensors)
    topics = _topic_patterns(query)
    terms = set(re.findall(r"\w+", query)) - _STOP_WORDS
    if not terms and not topics and not filters and not literals:
        return list(range(len(examples))), selected_tensors

    literal_aliases = {phrase for aliases in topics for phrase in aliases
                       if len(phrase) > 2 and _has(query, (phrase,))}
    rows = []
    for i, example in enumerate(examples):
        fields = {key: _normalized(example[key]) for key in ("group", "prompt", "target")}
        evidence = " ".join(fields.values())
        if (any(not _has(fields[key], (phrase,)) for key, phrase in filters)
                or any(not _has(evidence, (phrase,)) for phrase in literals)):
            continue
        if topics:
            hits = any(_has(fields["group"], aliases) for aliases in topics)
            if not hits:
                # A preset supplies known topic groups. For a user-defined group,
                # literal evidence can still mention a supported alias.
                hits = (bool(terms) and all(_has(evidence, (term,)) for term in terms)) or _has(
                    evidence, literal_aliases
                )
        else:
            hits = all(_has(evidence, (term,)) for term in terms)
        if hits:
            rows.append(i)
    return rows, selected_tensors
