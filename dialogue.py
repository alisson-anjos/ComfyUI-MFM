"""Keep generated speech grounded in explicit lines from the original user request."""
import re
from collections import Counter

_TAG = re.compile(r"<d\s*>\s*(?:\[[^\]\n]*\]\s*)?(.*?)\s*</d\s*>", re.I | re.S)
_QUOTE = r"""(?:"[^"\n]+"|“[^”\n]+”|«[^»\n]+»|‘[^’\n]+’|'[^'\n]+')"""
_CUE = (r"(?:says?|speaks?|sings?|whispers?|shouts?|repeats?|lyrics?|dialogue|"
        r"diz(?:em)?|falam?|cantam?|cantando|cantam juntos|letra|diálogo|dice|chante)")
_SPEAKER = r"(?:<Subject[ \t]+\d+>[ \t]*(?:\(S\d+\))?|\(S\d+\)|\bS\d+\b)"
_ATTR = rf"(?:{_SPEAKER}|\b(?:he|she|they|both men|the man|the woman)\b)[ \t]*"
_PREFIX = rf"(?:(?:{_ATTR})?\b{_CUE}\b[ \t]*[:：,]?[ \t]*|{_SPEAKER}[ \t]*[:：][ \t]*)"
_LINE = re.compile(rf"(?:(?P<prefix>{_PREFIX})(?P<spoken>{_TAG.pattern}|{_QUOTE})|(?P<tag>{_TAG.pattern}))(?:[.!?])?", re.I | re.S)
_SOURCE = re.compile(rf"\b{_CUE}\b[ \t]*[:：][ \t]*([^\n]+)", re.I)


def _words(match):
    line = match["spoken"] or match["tag"]
    tag = _TAG.fullmatch(line)
    if tag:
        return tag[1].strip()
    return line[1:-1].strip()


def clean_prompt(generated, manual):
    """Allow at most as many copies of each explicit line as the user wrote."""
    manual = manual or ""
    allowed = Counter(words for m in _LINE.finditer(manual) if (words := _words(m)))
    for match in _SOURCE.finditer(_LINE.sub("", manual)):
        allowed[match[1].strip()] += 1

    explicit_speech = bool(allowed) or re.search(
        r"\b(?:speak\w*|talk\w*|say\w*|sing\w*|conversation|dialogue|fala\w*|diz\w*|convers\w*|canta\w*|voz|diálogo|habla\w*)\b",
        manual, re.I)

    def replace(match):
        words = _words(match)
        if words is None:
            return match[0]
        if words and allowed[words]:
            allowed[words] -= 1
            return match[0]
        return ""

    text = _LINE.sub(replace, generated)
    if re.search(r"</?d\s*>", _TAG.sub("", text), re.I) or any(
            re.search(r"</?d\s*>", line, re.I) for line in _TAG.findall(text)):
        raise ValueError("Malformed dialogue tag. Regenerate or remove the broken tag.")
    if not explicit_speech and text != generated:
        # Discard stock sound summaries that only describe the rejected dialogue.
        text = re.sub(r"(?im)^(overall_soundscape:)[ \t]*(?:two (?:people|men|women) are speaking|a (?:man|woman)'s voice is (?:speaking clearly|clearly audible))\.?[ \t]*$", r"\1 N/A", text)
    if text != generated:
        text = re.sub(r"[ \t]+(?=\n|$)", "", text)
        text = re.sub(r"(?im)^(overall_soundscape|non_diegetic_music):[ \t]*(?=\n(?:\s*\w+:)|\Z)", r"\1: N/A", text)
    return text


class MFM_DialogueGuard:
    CATEGORY = "MFM / FaceMotion"
    FUNCTION = "filter_prompt"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "generated_prompt": ("STRING", {"forceInput": True, "tooltip": "Final text from the VLM, before H3 encoding."}),
            "manual_prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "Original request only. Use <d>[Language] exact words</d> for intentional dialogue or lyrics. Empty removes generated dialogue."}),
        }}

    def filter_prompt(self, generated_prompt, manual_prompt):
        return (clean_prompt(generated_prompt, manual_prompt),)
