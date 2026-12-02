import re

# --- 1. Emoji -> sentiment word (replaces default "fire"/"mouth") ---
EMOJI_MAP = {
    "🔥": "superb", "😮": "wow", "😲": "wow", "😍": "love", "❤️": "love",
    "👏": "great", "💯": "perfect", "🙏": "respect", "🤩": "amazing",
    "😂": "funny", "🤣": "funny", "😡": "angry", "👎": "bad", "😭": "sad",
}

# --- 2. Spelling variants -> canonical word ---
VARIANTS = {
    "anoh": "aano", "ano": "aano", "aanu": "aano",
    "veliya": "valiya", "valya": "valiya",
    "pwoli": "polichu", "poli": "polichu", "polichadukki": "polichu",
    "semma": "sema", "mokkai": "mokka",
}

# --- 3. Lexicon: word -> (meaning, polarity +1 / 0 / -1) ---
LEXICON = {
    "puli":    ("tiger, praise for a mighty person", +1),
    "valiya":  ("big, intensifier", 0),
    "aano":    ("'isn't it / is it' tag, exclamation", 0),
    "polichu": ("nailed it, brilliant", +1),
    "adipoli": ("awesome", +1),
    "kidu":    ("awesome", +1),
    "mass":    ("powerful, hero-style", +1),
    "sema":    ("superb", +1),
    "mokka":   ("boring, bad", -1),
    "waste":   ("waste", -1),
    "bore":    ("boring", -1),
    "bekar":   ("useless", -1),
    "zabardast": ("excellent", +1),
    "mast":    ("great", +1),
    "bakwaas": ("nonsense", -1),
    "superb":  ("emoji: positive, e.g. 🔥", +1),
    "wow":     ("emoji: surprise or awe", +1),
    "love":    ("emoji: love", +1),
    "great":   ("emoji: applause", +1),
    "amazing": ("emoji: amazed", +1),
    "perfect": ("emoji: perfect", +1),
    "respect": ("emoji: respect", +1),
    "funny":   ("emoji: laughing", +1),
    "angry":   ("emoji: angry", -1),
    "bad":     ("emoji: thumbs down", -1),
    "sad":     ("emoji: crying", -1),
}

STOP = {"aa", "karna", "the", "is", "a", "an", "to", "of", "and", "in"}
TIME_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")


def preprocess(text):
    """Use this cleaned text for BOTH the model and the explanation."""
    for emo, word in EMOJI_MAP.items():
        text = text.replace(emo, f" {word} ")
    text = TIME_RE.sub(" ", text)
    words = re.findall(r"[a-zA-Z']+", text.lower())
    return [VARIANTS.get(w, w) for w in words]


def explain_prediction(text, label, conf, token_weights, uncertain_below=0.6):
    """
    text          : original comment
    label         : model label, "Positive" or "Negative"
    conf          : model confidence 0..1
    token_weights : LIME exp.as_list(), e.g. [("anoh", 0.21), ("puli", 0.12)]
                    positive weight = pushes toward the predicted label
    """
    words = preprocess(text)
    hits = [(w, *LEXICON[w]) for w in dict.fromkeys(words) if w in LEXICON]
    score = sum(p for _, _, p in hits)
    lex_label = "Positive" if score > 0 else "Negative" if score < 0 else None

    # top drivers from LIME, ignoring timestamps and filler
    drivers = []
    for tok, wt in sorted(token_weights, key=lambda x: -abs(x[1])):
        t = VARIANTS.get(tok.lower(), tok.lower())
        if TIME_RE.fullmatch(tok) or t in STOP:
            continue
        drivers.append((t, wt))
        if len(drivers) == 3:
            break
    unknown = [t for t, _ in drivers if t not in LEXICON]

    # decide final label
    flags = []
    final = label
    if lex_label and lex_label != label:
        final = "Uncertain"
        flags.append(f"Model says {label} but the words' meanings suggest {lex_label}.")
    elif not hits and conf < uncertain_below:
        final = "Uncertain"
        flags.append("No recognised sentiment words and low confidence.")
    elif unknown and not hits:
        flags.append("Model relied on words it may not understand.")

    # build the human-readable reason
    parts = [f"The model predicted {label} ({conf:.0%} confidence)."]
    if hits:
        meanings = "; ".join(
            f"'{w}' = {m} ({'positive' if p > 0 else 'negative' if p < 0 else 'neutral'})"
            for w, m, p in hits
        )
        parts.append(f"Recognised words: {meanings}.")
    else:
        parts.append("No known sentiment words were found in this comment.")
    if drivers:
        d = ", ".join(f"'{t}' ({'toward' if wt > 0 else 'against'} {label})" for t, wt in drivers)
        parts.append(f"Words that influenced the model most: {d}.")
    if unknown:
        parts.append(f"Not in the lexicon, so unreliable: {', '.join(repr(u) for u in unknown)}.")
    parts.extend(flags)
    parts.append(f"Final result: {final}.")

    return {
        "model_label": label,
        "final_label": final,
        "confidence": round(conf, 2),
        "lexicon_hits": [{"word": w, "meaning": m, "polarity": p} for w, m, p in hits],
        "drivers": [{"word": t, "weight": round(wt, 3)} for t, wt in drivers],
        "flags": flags,
        "reason": " ".join(parts),
    }