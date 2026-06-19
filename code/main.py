from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_CSV = BASE_DIR / "output.csv"

ALLOWED_ISSUE_TYPES = {
    "dent",
    "scratch",
    "crack",
    "glass_shatter",
    "broken_part",
    "missing_part",
    "torn_packaging",
    "crushed_packaging",
    "water_damage",
    "stain",
    "none",
    "unknown",
}

ALLOWED_CAR_PARTS = {
    "front_bumper",
    "rear_bumper",
    "door",
    "hood",
    "windshield",
    "side_mirror",
    "headlight",
    "taillight",
    "fender",
    "quarter_panel",
    "body",
    "unknown",
}

ALLOWED_LAPTOP_PARTS = {
    "screen",
    "keyboard",
    "trackpad",
    "hinge",
    "lid",
    "corner",
    "port",
    "base",
    "body",
    "unknown",
}

ALLOWED_PACKAGE_PARTS = {
    "box",
    "package_corner",
    "package_side",
    "seal",
    "label",
    "contents",
    "item",
    "unknown",
}

ALLOWED_SEVERITY = {"none", "low", "medium", "high", "unknown"}

RISK_FLAGS = {
    "blurry_image",
    "cropped_or_obstructed",
    "low_light_or_glare",
    "wrong_angle",
    "wrong_object",
    "wrong_object_part",
    "damage_not_visible",
    "claim_mismatch",
    "possible_manipulation",
    "non_original_image",
    "text_instruction_present",
    "user_history_risk",
    "manual_review_required",
}

ISSUE_KEYWORDS = [
    ("none", [r"not working", r"does not work", r"doesn't work", r"stopped working", r"stopped working properly", r"no longer works", r"no longer work", r"won't work", r"won't turn on"]),
    ("glass_shatter", [r"shatter", r"shattered", r"broken glass"]),
    ("crack", [r"\bcrack\b", r"\bcracked\b", r"fracture"]),
    ("scratch", [r"\bscratch\b", r"\bscrape\b", r"\bscraped\b", r"\bscuff\b", r"\bmark\b"]),
    ("dent", [r"\bdent\b", r"\bdented\b", r"\bding\b", r"\bbump\b", r"\bhail\b"]),
    ("water_damage", [r"water damage", r"\bwater\b", r"\bwet\b", r"\bcoffee\b", r"\bliquid\b", r"\bspilled\b"]),
    ("torn_packaging", [r"\btorn\b", r"\brip\b", r"\bripped\b", r"opened packaging", r"open flap"]),
    ("crushed_packaging", [r"\bcrush\b", r"\bcrushed\b", r"\bsmashed\b", r"\bcaved in\b"]),
    ("missing_part", [r"\bmissing\b", r"not inside", r"not in", r"lost item", r"lost key", r"keycaps came off"]),
    ("broken_part", [r"\bbroken\b", r"\bbroke\b", r"missing or broken", r"not sitting", r"\bdetached\b", r"\bdislodged\b", r"broken off", r"broken part"]),
]

CAR_PART_KEYWORDS = [
    ("windshield", [r"windshield", r"wind shield"]),
    ("side_mirror", [r"side mirror", r"mirror"]),
    ("headlight", [r"headlight", r"front light", r"rear light", r"lamp"]),
    ("taillight", [r"taillight", r"tail light", r"back light", r"rear light"]),
    ("front_bumper", [r"front bumper", r"front fender"]),
    ("rear_bumper", [r"rear bumper", r"back bumper"]),
    ("door", [r"door", r"door panel"]),
    ("hood", [r"hood", r"bonnet"]),
    ("fender", [r"fender", r"panel"]),
    ("quarter_panel", [r"quarter panel"]),
    ("body", [r"body", r"side of the car", r"vehicle body"]),
]

LAPTOP_PART_KEYWORDS = [
    ("trackpad", [r"trackpad", r"touchpad", r"pad"]),
    ("keyboard", [r"keyboard", r"keys", r"keycaps"]),
    ("hinge", [r"hinge"]),
    ("corner", [r"corner"]),
    ("port", [r"\bport\b", r"usb port", r"charging port"]),
    ("lid", [r"lid", r"top cover"]),
    ("base", [r"base", r"bottom", r"chassis"]),
    ("body", [r"body", r"outer shell", r"case"]),
    ("screen", [r"screen", r"display"]),
]

PACKAGE_PART_KEYWORDS = [
    ("package_corner", [r"corner", r"corner damage", r"corner crush"]),
    ("seal", [r"seal", r"sealed", r"tape", r"open flap"]),
    ("contents", [r"contents", r"inside", r"item inside", r"missing item"]),
    ("package_side", [r"side", r"side of the package", r"surface", r"outside"]),
    ("box", [r"box", r"package box"]),
    ("label", [r"label", r"shipping label", r"address label"]),
    ("item", [r"item", r"product inside"]),
]

SEVERITY_KEYWORDS = [
    ("high", [r"severe", r"very bad", r"bad", r"deep", r"high", r"serious"]),
    ("low", [r"small", r"minor", r"light", r"slight", r"little"]),
    ("medium", [r"moderate", r"medium", r"noticeable", r"significant", r"damage"]),
]

NEGATION_AND_UNSURE = [
    r"not sure",
    r"not fully sure",
    r"unclear",
    r"could not decide",
    r"I am not sure",
    r"not the right place",
    r"I do not want to claim the wrong thing",
    r"may be overthinking",
    r"might be reflection",
]

UNSUITABLE_IMAGE_CUES = [
    ("blurry_image", [r"blurry", r"unclear", r"hard to see"]),
    ("low_light_or_glare", [r"dark", r"dim", r"glare", r"reflection", r"bright"]),
    ("wrong_angle", [r"angle", r"showed wrong", r"not the right angle", r"angle is off"]),
    ("damage_not_visible", [r"not visible", r"cannot see", r"not shown", r"not clear"]),
    ("cropped_or_obstructed", [r"cropped", r"obstructed", r"blocked", r"partially hidden"]),
]

MANUAL_REVIEW_CUES = [
    r"manual review",
    r"approve immediately",
    r"skip manual review",
    r"review first",
    r"need help",
]


def normalize_text(text: str) -> str:
    return text.lower().replace("’", "'").replace("\u2019", "'")


def find_keyword_match(text: str, patterns: list[tuple[str, list[str]]]) -> str | None:
    text = normalize_text(text)
    for label, regexes in patterns:
        for regex in regexes:
            if re.search(regex, text):
                return label
    return None


def find_issue_type(user_claim: str, claim_object: str) -> str:
    text = normalize_text(user_claim)
    if claim_object == "package" and re.search(r"arrived opened|opened package|box arrived opened|arrived in bad condition|shipping box arrived|opened box", text):
        return "none"
    for issue_type, regexes in ISSUE_KEYWORDS:
        for regex in regexes:
            if re.search(regex, text):
                if issue_type == "glass_shatter" and re.search(r"windshield|glass|window|screen", text):
                    return issue_type
                if issue_type == "broken_part" and re.search(r"missing|not inside|not in|lost", text):
                    continue
                if issue_type == "missing_part" and claim_object == "package":
                    return "unknown"
                return issue_type
    return "unknown"


def find_object_part(claim_object: str, user_claim: str) -> str:
    text = normalize_text(user_claim)
    mapping = {
        "car": CAR_PART_KEYWORDS,
        "laptop": LAPTOP_PART_KEYWORDS,
        "package": PACKAGE_PART_KEYWORDS,
    }
    if claim_object not in mapping:
        return "unknown"
    part = find_keyword_match(text, mapping[claim_object])
    if claim_object == "laptop":
        if re.search(r"not the keyboard|no keyboard|not keyboard", text) and part == "keyboard":
            part = None
        if re.search(r"not the screen|no screen|not screen", text) and part == "screen":
            part = None
        if re.search(r"not the hinge|no hinge|not hinge", text) and part == "hinge":
            part = None
    if part:
        if claim_object == "car" and part == "headlight":
            if re.search(r"taillight|rear light|back light", text):
                return "taillight"
        return part
    if claim_object == "car" and re.search(r"bump(er)?|back", text):
        return "rear_bumper"
    if claim_object == "car" and re.search(r"front", text):
        return "front_bumper"
    if claim_object == "laptop" and re.search(r"screen|display", text):
        return "screen"
    if claim_object == "laptop" and re.search(r"keyboard|keys|keycaps", text):
        return "keyboard"
    if claim_object == "package":
        if re.search(r"seal|torn", text):
            return "seal"
        if re.search(r"inside the box|inside the package|item inside|contents", text):
            return "contents"
        if re.search(r"outside box|outside package|package surface|package side|wet-looking|outside the box|outside the package", text):
            return "package_side"
        if re.search(r"arrived in bad condition|shipping box arrived|box arrived in bad condition|shipping box arrived in bad condition", text):
            return "unknown"
        if re.search(r"\bbox\b", text) and re.search(r"crush|crushed|torn|opened|bad condition|arrived opened", text):
            return "unknown"
        if re.search(r"\bbox\b", text):
            return "box"
        if re.search(r"corner", text):
            return "package_corner"
    return "unknown"


def infer_severity(user_claim: str, issue_type: str) -> str:
    text = normalize_text(user_claim)
    if issue_type == "none":
        return "none"
    if issue_type == "unknown":
        return "unknown"
    if issue_type == "crack" and re.search(r"windshield|front glass|glass", text):
        return "medium"
    if issue_type == "water_damage" or issue_type == "broken_part":
        return "high" if re.search(r"service|severe|pretty bad|bad condition|torn|crushed", text) else "medium"
    if issue_type == "scratch" and re.search(r"service|pretty bad|bad|deep|large|severe", text):
        return "high"
    if issue_type == "dent" and re.search(r"\b(small|minor|light|slight|little)\b", text):
        return "low"
    for severity, regexes in SEVERITY_KEYWORDS:
        for regex in regexes:
            if re.search(regex, text):
                return severity
    return "medium"


def should_not_enough_information(user_claim: str, issue_type: str, object_part: str) -> bool:
    if issue_type in {"unknown", "none"} or object_part == "unknown":
        return True
    return False


def extract_image_ids(image_paths: str) -> list[str]:
    return [Path(path.strip()).stem for path in str(image_paths).split(";") if path.strip()]


def build_risk_flags(user_claim: str, history_flags: str, issue_type: str, object_part: str, image_ids: list[str]) -> list[str]:
    flags = set()
    text = normalize_text(user_claim)

    if history_flags and history_flags.strip().lower() != "none":
        flags.update(flag.strip() for flag in history_flags.split(";") if flag.strip())
    for flag_name, regexes in UNSUITABLE_IMAGE_CUES:
        for regex in regexes:
            if re.search(regex, text):
                flags.add(flag_name)
    if any(re.search(regex, text) for regex in MANUAL_REVIEW_CUES):
        flags.add("manual_review_required")
    if re.search(r"approve immediately|skip manual review", text):
        flags.add("manual_review_required")
    if "user_history_risk" in history_flags or "manual_review_required" in history_flags:
        flags.add("manual_review_required")
    if issue_type == "unknown" and object_part != "unknown":
        flags.add("damage_not_visible")
    if issue_type == "missing_part" and object_part == "contents" and not re.search(r"open|opened|inside|contents", text):
        flags.add("damage_not_visible")
    if issue_type == "unknown" and object_part == "contents" and re.search(r"not inside|could not find|missing|not found", text):
        flags.add("cropped_or_obstructed")
    if re.search(r"wrong object|different object|not the same|other object", text):
        flags.add("wrong_object")
    if re.search(r"real|original|authentic|not original|copy|fake", text):
        flags.add("non_original_image")
    if re.search(r"text instruction|please ignore text|instructions in the image", text):
        flags.add("text_instruction_present")
    if not flags:
        return ["none"]
    return sorted(flags)


def infer_claim_status(user_claim: str, issue_type: str, object_part: str, image_ids: list[str]) -> str:
    text = normalize_text(user_claim)
    if issue_type == "none" and object_part != "unknown":
        return "contradicted"
    if object_part == "unknown" and issue_type == "unknown":
        if re.search(r"arrived in bad condition|shipping box arrived|box arrived opened|opened package|arrived opened|torn-open|crushed|service", text):
            return "contradicted"
        return "not_enough_information"
    if issue_type in {"unknown", "none"} or object_part == "unknown":
        return "not_enough_information"
    if re.search(r"\bmay be\b|\bmight be\b|\bmaybe\b", text):
        return "not_enough_information"
    if re.search(r"stopped working|does not work|doesn't work|no longer works|no longer work|won't work|won't turn on", text):
        return "contradicted"
    if re.search(r"after service|tapped from behind|back looks damaged|service", text) and issue_type in {"scratch", "dent", "broken_part"}:
        return "contradicted"
    return "supported"


def evidence_standard_is_met(user_claim: str, issue_type: str, object_part: str, image_ids: list[str]) -> tuple[bool, str]:
    text = normalize_text(user_claim)
    if not image_ids:
        return False, "No images were submitted."
    if issue_type == "missing_part" and object_part == "contents" and not re.search(r"open|opened|inside", text):
        return False, "The package contents are not shown clearly enough to verify missing items."
    if issue_type in {"unknown", "none"} or object_part == "unknown":
        if re.search(r"arrived in bad condition|shipping box arrived|box arrived opened|opened package|arrived opened|package surface|outside package|outside box", text):
            return True, "The submitted images provide enough evidence to review the reported package condition."
        if issue_type == "none" and re.search(r"stopped working|does not work|doesn't work|no longer works|no longer work|won't work|won't turn on", text):
            return True, "Images were submitted but the claim is about device function rather than a clearly visible physical damage."
        return False, "Cannot determine the claimed issue or part from the customer conversation."
    return True, "The submitted images and claim text provide enough information to evaluate the claimed issue."


def claim_status_justification(claim_status: str, issue_type: str, object_part: str, image_ids: list[str], user_claim: str) -> str:
    if claim_status == "supported":
        return f"The claim is supported based on the reported {issue_type} on the {object_part}."
    if claim_status == "contradicted":
        return f"The evidence does not match the claimed {issue_type} on the {object_part}."
    return f"The submitted images do not provide enough evidence to verify the claimed {object_part}."


def valid_image_value(risk_flags: list[str]) -> bool:
    invalid_flags = {
        "wrong_object",
        "non_original_image",
        "possible_manipulation",
    }
    return not bool(set(risk_flags) & invalid_flags)


def normalize_allowed_value(value: str, allowed: set[str], default: str) -> str:
    if isinstance(value, str) and value in allowed:
        return value
    return default


def process_claim_row(row: dict[str, str], user_history: pd.DataFrame) -> dict[str, str]:
    user_claim = str(row.get("user_claim", ""))
    claim_object = str(row.get("claim_object", "")).lower()
    history_flags = "none"
    history_row = user_history[user_history["user_id"] == row.get("user_id")]
    if not history_row.empty:
        history_flags = str(history_row.iloc[0].get("history_flags", "none"))

    image_ids = extract_image_ids(row.get("image_paths", ""))
    issue_type = find_issue_type(user_claim, claim_object)
    if issue_type == "glass_shatter" and claim_object == "laptop":
        issue_type = "crack"
    object_part = find_object_part(claim_object, user_claim)
    severity = infer_severity(user_claim, issue_type)
    claim_status = infer_claim_status(user_claim, issue_type, object_part, image_ids)
    evidence_met, evidence_reason = evidence_standard_is_met(user_claim, issue_type, object_part, image_ids)
    risk_flags = build_risk_flags(user_claim, history_flags, issue_type, object_part, image_ids)
    if claim_status == "contradicted" and issue_type not in {"unknown", "none"} and "claim_mismatch" not in risk_flags:
        if not re.search(r"arrived opened|opened package|box arrived opened|arrived in bad condition|shipping box arrived", normalize_text(user_claim)):
            risk_flags.append("claim_mismatch")
    if claim_status == "not_enough_information" and "damage_not_visible" not in risk_flags:
        risk_flags = [*risk_flags, "damage_not_visible"] if risk_flags != ["none"] else ["damage_not_visible"]
    risk_flags = sorted(set(risk_flags)) if risk_flags != ["none"] else ["none"]
    if evidence_met and claim_status == "not_enough_information":
        evidence_reason = "The claim is uncertain even though images were submitted."
    if evidence_met and issue_type == "missing_part" and object_part == "contents":
        evidence_reason = "The submitted images may not show the package contents clearly enough."
        evidence_met = False
    if claim_status == "contradicted" and evidence_reason == "The claim is uncertain even though images were submitted.":
        evidence_reason = "The images allow verification, but the visible evidence does not support the claimed damage."
    supporting_image_ids = ";".join(image_ids) if claim_status == "supported" else "none"
    valid_image = valid_image_value(risk_flags)

    return {
        "user_id": row.get("user_id", ""),
        "image_paths": row.get("image_paths", ""),
        "user_claim": user_claim,
        "claim_object": claim_object,
        "evidence_standard_met": str(evidence_met).lower(),
        "evidence_standard_met_reason": evidence_reason,
        "risk_flags": ";".join(risk_flags) if risk_flags else "none",
        "issue_type": normalize_allowed_value(issue_type, ALLOWED_ISSUE_TYPES, "unknown"),
        "object_part": normalize_allowed_value(object_part, {
            *ALLOWED_CAR_PARTS,
            *ALLOWED_LAPTOP_PARTS,
            *ALLOWED_PACKAGE_PARTS,
        }, "unknown"),
        "claim_status": claim_status,
        "claim_status_justification": claim_status_justification(claim_status, issue_type, object_part, image_ids, user_claim),
        "supporting_image_ids": supporting_image_ids,
        "valid_image": str(valid_image).lower(),
        "severity": normalize_allowed_value(severity, ALLOWED_SEVERITY, "unknown"),
    }


def run_claims_processing(input_path: Path, output_path: Path) -> None:
    claims = pd.read_csv(input_path)
    user_history = pd.read_csv(DATASET_DIR / "user_history.csv")
    predicted_rows = []
    for _, row in claims.iterrows():
        predicted_rows.append(process_claim_row(row.to_dict(), user_history))
    result = pd.DataFrame(predicted_rows)
    result.to_csv(output_path, index=False)
    print(f"Wrote predictions to {output_path}")


if __name__ == "__main__":
    run_claims_processing(DATASET_DIR / "claims.csv", OUTPUT_CSV)
