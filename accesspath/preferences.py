"""Preview explicit edits to the current mobility settings."""
import re

RULES = {
    ("step_free", True): r"(?:avoid|no) (?:stairs|steps)|(?:a )?step[- ]free(?: route)?",
    ("step_free", False): r"(?:stairs|steps) (?:are )?(?:okay|ok|fine|allowed)",
    ("smooth", True): r"(?:prefer )?smooth (?:surfaces|pavement)|avoid (?:uneven|rough) (?:ground|surfaces)",
    ("smooth", False): r"(?:rough|uneven) (?:ground|surfaces) (?:are |is )?(?:okay|ok|fine)",
    ("profile", "Powered wheelchair"): r"(?:a |an )?(?:powered|electric) wheelchair",
    ("profile", "Manual wheelchair"): r"(?:a )?manual wheelchair",
    ("profile", "Walking aid"): r"(?:a )?(?:walking aid|cane|walker)",
}
GRADE = r"(?:max(?:imum)? (?:grade|slope)(?: of)?|grade limit(?: of)?) (-?\d+(?:\.\d+)?)\s*(?:%|percent)"

def preview(text, current):
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 800:
        raise ValueError("Enter 1 to 800 characters.")
    proposals = {}
    unresolved = []
    for raw in re.split(r"[,;\n]|(?<!\d)\.(?!\d)|\band\b", text.lower()):
        clause = raw.strip(" .!?")
        if not clause:
            continue
        phrase = re.sub(r"^(?:i use |i need |i want |please )", "", clause)
        hit = next(((k,v) for (k,v), pattern in RULES.items() if re.fullmatch(pattern,phrase)), None)
        grade = re.fullmatch(GRADE, phrase)
        if grade and 0 <= float(grade[1]) <= 100:
            hit = ("max_grade", float(grade[1]))
        if hit is None:
            unresolved.append(clause)
        else:
            key, value = hit
            proposals.setdefault(key,set()).add(value)
    result = dict(current)
    for key, values in proposals.items():
        if len(values) == 1:
            result[key] = next(iter(values))
        else:
            unresolved.append("Conflicting requests for "+key)
    return dict(**result, unresolved=unresolved)
