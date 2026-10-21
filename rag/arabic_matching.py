"""Complete Arabic phrase matching for temporal markers."""
import re

def contains_phrase(text, phrase):
    text = re.sub(r'[ً-ْـ]', '', text or '')
    phrase = re.sub(r'[ً-ْـ]', '', phrase)
    pattern = re.escape(phrase).replace(r'\ ', r'\s+')
    return bool(re.search(r'(?<!\w)(?:و|ف|ب|ل|ك)?' + pattern + r'(?!\w)', text))
