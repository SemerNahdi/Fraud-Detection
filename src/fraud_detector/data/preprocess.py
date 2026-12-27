"""Text cleaning and tokenization, shared by training and serving.

Cleaning rules are the same for every domain and fire only on content (a tag, a URL, a
handle). Per-domain rules would leak the domain into the text at training time and could
not be applied at serving time, when the domain is not known yet. The domain-specific
part is the token budget, ``DataConfig.max_length``.
"""

import html
import re
import unicodedata

import numpy as np

# Characters kept from each end of extreme documents (the longest row in DIFrauD is 1M chars).
# 512 tokens is roughly 2,500 characters, so this never removes text the model would see.
_HEAD_CHARS, _TAIL_CHARS = 20_000, 10_000
# Share of the token budget given to the start of a long document; the rest goes to its end.
_HEAD_FRACTION = 0.75

_SCRIPT = re.compile(r"<(script|style)\b[^>]{0,500}>.{0,5000}?</\1>", re.I | re.S)
# Known tags only: a generic <...> pattern would also delete "<bob@example.com>" and "a < b > c".
_TAG = re.compile(
    r"</?(?:html|head|body|title|meta|link|div|span|p|br|hr|a|b|i|u|em|strong|font|center|img|"
    r"table|tbody|thead|tr|td|th|ul|ol|li|h[1-6]|form|input|button|blockquote|pre)\b[^<>]{0,500}>",
    re.I,
)
_URL = re.compile(r"(?:https?://|www\.)[^\s<>\"']+", re.I)
_EMAIL = re.compile(r"\b[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63}){1,5}")
_HANDLE = re.compile(r"(?<![\w@])@\w{2,30}")
# Zero-width and bidi characters used to break up trigger words, and unpaired surrogates.
_INVISIBLE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060\ufeff\u00ad\ud800-\udfff]")
_SPACE = re.compile(r"\s+")
_ENCODE_CHUNK = 1000


def clean_text(text: str) -> str:
    """Normalize one message. Currency, digits, case and punctuation are kept: they are cues."""
    if len(text) > _HEAD_CHARS + _TAIL_CHARS:
        text = f"{text[:_HEAD_CHARS]} {text[-_TAIL_CHARS:]}"
    text = html.unescape(text)
    text = _SCRIPT.sub(" ", text)
    text = _TAG.sub(" ", text)
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE.sub("", text).replace("\ufffd", " ")
    text = _URL.sub(" <URL> ", text)
    text = _EMAIL.sub(" <EMAIL> ", text)
    text = _HANDLE.sub(" <USER> ", text)
    return _SPACE.sub(" ", text).strip()


def encode(tokenizer, texts: list[str], max_lengths: list[int]) -> list[np.ndarray]:
    """Tokenize cleaned texts to unpadded id arrays.

    Documents over budget keep their beginning and end, where scams put the hook and the
    call to action.
    """
    encoded = []
    # In chunks: the tokenizer's own results take 3 GB for the whole training set.
    for start in range(0, len(texts), _ENCODE_CHUNK):
        raw = tokenizer(
            texts[start : start + _ENCODE_CHUNK],
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
            verbose=False,
        )["input_ids"]
        limits = max_lengths[start : start + _ENCODE_CHUNK]
        for ids, limit in zip(raw, limits, strict=True):
            budget = limit - 2
            if len(ids) > budget:
                head = int(budget * _HEAD_FRACTION)
                ids = ids[:head] + ids[len(ids) - (budget - head) :]
            encoded.append(
                np.asarray([tokenizer.cls_token_id, *ids, tokenizer.sep_token_id], dtype=np.int32)
            )
    return encoded
