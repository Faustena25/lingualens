import os, re
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

BASE = os.path.dirname(os.path.abspath(__file__))
# Switch models without editing code:  $env:LINGUALENS_MODEL="lingualens_v2"
MODEL_DIR = os.path.join(BASE, os.environ.get("LINGUALENS_MODEL", "lingualens_final"))

torch.set_num_threads(max(1, os.cpu_count() or 1))

tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).eval()
id2label = {int(k): v.capitalize() for k, v in model.config.id2label.items()}
names = [id2label[i] for i in range(len(id2label))]


def _probs(texts):
    texts = [str(t) for t in texts]
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=128)
    with torch.no_grad():
        return torch.softmax(model(**enc).logits, dim=-1)


def predict_sentiment(texts):
    if isinstance(texts, str):
        texts = [texts]
    out = []
    for p in _probs(texts):
        out.append({
            "label": id2label[int(p.argmax())],
            "scores": {id2label[i]: round(float(p[i]), 3) for i in range(len(p))},
        })
    return out


_explainer = None


def _get_explainer():
    global _explainer
    if _explainer is None:
        import shap
        f = lambda t: _probs(t).numpy()
        _explainer = shap.Explainer(f, shap.maskers.Text(tok), output_names=names)
    return _explainer


STOP = {"is", "my", "the", "a", "an", "to", "of", "and", "in", "it", "for", "i", "me",
        "we", "you", "he", "she", "that", "this", "on", "at", "with", "was", "are", "be"}


def _clean(w):
    return re.sub(r"^\W+|\W+$", "", w)


def _word_attributions(sv_i, pred):
    vals = sv_i.values[:, pred]
    toks = list(sv_i.data)
    words, cur, cur_val = [], "", 0.0
    for k, (t, v) in enumerate(zip(toks, vals)):
        cur += t.strip()
        cur_val += v
        if t.endswith(" ") or k == len(toks) - 1:
            w = _clean(cur)
            if w and w.lower() not in STOP:
                words.append((w, cur_val))
            cur, cur_val = "", 0.0
    return sorted(words, key=lambda x: -abs(x[1]))


def _fmt(items, original):
    orig = (original or "").lower()
    out = []
    for w, _ in items:
        tag = " (from the emoji)" if original and w.lower() not in orig else ""
        out.append(f'"{w}"{tag}')
    return ", ".join(out)


def _reason(label, scores, sup, opp, original):
    conf = scores[label]
    level = ("very confident" if conf >= 0.9 else
             "fairly confident" if conf >= 0.75 else "not very sure")
    s = f"The model predicts {label} ({conf:.0%}, {level})."
    if sup:
        s += f" It mainly decided this because of {_fmt(sup[:3], original)}, which point towards {label}."
    else:
        s += " No single word stood out; the overall wording decided it."
    if opp:
        s += f" {_fmt(opp[:2], original)} pulled slightly the other way, but not enough to change the result."
    others = sorted(((k, v) for k, v in scores.items() if k != label), key=lambda x: -x[1])
    if others and others[0][1] >= 0.15:
        s += f" {others[0][0]} was the second choice at {others[0][1]:.0%}."
    return s


def explain_text(text, original=None, top_k=6, max_evals=150, batch_size=16):
    info = predict_sentiment(text)[0]
    pred = names.index(info["label"])
    sv_i = _get_explainer()([text], max_evals=max_evals, batch_size=batch_size)[0]
    words = _word_attributions(sv_i, pred)

    def pack(items):
        return [{"word": w, "score": round(float(v), 3)} for w, v in items[:top_k]]

    sup = [x for x in words if x[1] > 0]
    opp = [x for x in words if x[1] < 0]
    return {
        "label": info["label"],
        "scores": info["scores"],
        "reason": _reason(info["label"], info["scores"], sup, opp, original),
        "top_words": pack(words),
        "supporting": pack(sup),
        "opposing": pack(opp),
    }