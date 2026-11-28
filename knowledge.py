"""Small, source-grounded bathroom support index, separate from product records."""

import re

from retrieval import search_terms
from measurements import MEASURE, to_mm


SOURCES = {
    "NIST length units": "https://www.nist.gov/pml/owm/si-units-length",
    "Swagelok thread identification guide": "https://www.swagelok.com/downloads/webcatalogs/en/MS-13-77.pdf",
    "Bristan product FAQs": "https://www.bristan.com/Customer-Service/FAQs",
    "Bristan tap fitting drawings": "https://www.bristan.com/product-files/546895/fitting-instructions.pdf",
    "hansgrohe shower FAQ": "https://www.hansgrohe.com/service/faq/showers",
    "GROHE shower and hose catalogue": "https://cdn.cloud.grohe.com/Web/local_PDF/en_GB/MPL_UK_2023_lr/original/MPL_UK_2023_lr.pdf",
    "Fluidmaster troubleshooting instructions": "https://www.fluidmaster.com/wp-content/uploads/2016/12/400cr_installation_instructions_engish.pdf",
    "Moen handle identification guide": "https://solutions.moen.com/Article_Library/Single_Handle_Shower%3A_M-Core_How_to_Identify_My_Handle_Mechanism",
    "hansgrohe hose connection instructions": "https://assets.hansgrohe.com/mam/celum/celum_assets/16__hruh1096_pdf.pdf",
}

LEAK = r"\b(?:leak\w*|drip\w*|water escap\w*)\b"
JOINT = r"\b(?:connection|connector|joint|nut|coupling|thread\w*|where .* (?:joins|connects|screws))\b"


def reports_leak(text):
    active = re.sub(r"\b(?:no|not|isn['’]t|aren['’]t|stopped)\s+(?:a\s+)?(?:leak\w*|drip\w*)\b",
                    "", text, flags=re.I)
    return bool(re.search(LEAK, active, re.I))


def connection_guidance():
    return ("With the shower off, measure across the outer crests of an accessible male thread with calipers. "
            "For a female connection, use the manufacturer’s drawing or measure its matching male fitting. "
            "Also check thread pitch and the marked thread standard. A matching diameter alone doesn’t confirm fit.",
            "Swagelok thread identification guide")

GUIDES = {
    "fixed shower head": ("Measure the spray face straight across at its widest point. For a rectangular face, measure both edges. "
                          "Check the model drawing for the shower-arm connection and any clearance needed.",
                          "GROHE shower and hose catalogue"),
    "handheld shower head": ("Measure across the widest part of the spray face if size matters. For fit, check the handset and hose "
                            "connection markings or the model documentation.", "hansgrohe shower FAQ"),
    "shower hose": ("Lay the hose flat without stretching it and measure end to end with a tape. Check the marked connection "
                   "standard at both ends, as well as the length listed by the manufacturer.", "GROHE shower and hose catalogue"),
    "basin waste": ("Check whether your basin has an overflow. With the fitting safely accessible, measure straight across the drain "
                   "opening and note the outlet connection. Compare both with the waste drawing.", "Bristan product FAQs"),
    "bath tap": ("For a tap with two mounts, measure from the centre of one mounting hole to the centre of the other. "
                 "Check the spout reach and the inlet connection against the fitting drawing.", "Bristan tap fitting drawings"),
    "basin mixer tap": ("Check the mounting-hole diameter, clearance below the basin and how far the spout must reach. "
                       "Compare those with the model fitting drawing.", "Bristan tap fitting drawings"),
    "control handle": ("Look for the mixer model and the shape of the exposed fitting. If already safely removed, measure across "
                       "the fitting with calipers. Ask the manufacturer to confirm the handle fits that model.",
                       "Moen handle identification guide"),
    "tap handle": ("Look for the tap model and note the shape of the stem. If already safely removed, measure across the stem "
                   "and check that the fixing position matches the model’s parts drawing.", "Bristan tap fitting drawings"),
}

# Each entry is a concise paraphrase with one attributable primary source.
DOCUMENTS = (
    ("measurement", "thread size pitch bsp bspp bspt npt diameter connection caliper",
     "Use calipers across the thread crests and a pitch gauge to check spacing. Compare diameter, pitch and thread form with a "
     "thread chart. A nominal marking such as G 1/2 does not mean the thread measures half an inch across.",
     "Swagelok thread identification guide"),
    ("measurement", "convert unit inch inches cm mm measurement ruler tape",
     "One centimetre is 10 millimetres. One inch is exactly 25.4 millimetres. Use a ruler, tape or calipers on the part. "
     "I can’t determine exact dimensions from an ordinary photo.", "NIST length units"),
    ("knowledge", "waste overflow slotted unslotted basin drain stopper purpose",
     "A basin waste carries water from the bowl to the drain. Bristan advises using a slotted waste with a basin overflow "
     "and an unslotted waste without one. Check the basin and waste drawings before ordering.", "Bristan product FAQs"),
    ("knowledge", "shower hose handheld handset fixed head connection purpose universal compatibility",
     "A handheld head attaches to a hose, while a fixed head mounts to an arm or outlet. Some models fit standard hoses, "
     "but confirm the connection in the documentation for your exact model.", "hansgrohe shower FAQ"),
    ("knowledge", "tap bath basin installation install fitting instructions model pressure maintenance",
     "Use the fitting instructions for your exact tap. Check the specified installation dimensions and supply requirements "
     "before fitting it. Ask a qualified plumber if the model or installation is uncertain.", "Bristan tap fitting drawings"),
    ("troubleshooting", "toilet cistern keeps running flush refill flapper fill valve trickling overflow",
     "Intermittent refilling can point to a leak past the flapper. Continuous running can also involve the fill valve. "
     "If you can safely look inside, does water rise into the overflow tube?", "Fluidmaster troubleshooting instructions"),
    ("troubleshooting", "shower head weak spray limescale clean maintenance cleaning blocked nozzle",
     "Limescale on the head can restrict spray. Check the cleaning instructions for your model. On hansgrohe QuickClean models, "
     "you can rub deposits off the flexible nozzles. Is the weak spray limited to this shower head?", "hansgrohe shower FAQ"),
)


def route_intent(text, has_photo=False):
    text = text.casefold()
    if re.search(r"\b(?:human|specialist|adviser|advisor|agent|ticket|speak to someone|talk to someone)\b", text):
        return "human"
    if re.search(r"\b(?:convert|how (?:do|can|should) i measure|what (?:do i|should i) measure|how to measure|"
                 r"where (?:do|should) i measure|which measurements|help measuring)\b", text) or (
        re.search(MEASURE, text, re.I) and re.search(r"\b(?:in|to) (?:mm|cm|inches|millimetres|centimetres)\b", text)
    ):
        return "measurement"
    if has_photo or re.search(r"\b(?:identify|what (?:part|product) is|what is this)\b", text):
        return "identification"
    if reports_leak(text):
        return "troubleshooting"
    if re.search(r"\b(?:will (?:it|this|that) fit|does (?:it|this|that) fit|(?:is|are) .+ compatible|"
                 r"(?:whether|if) .{1,60}\b(?:will|would|does|can) fit|"
                 r"(?:will|does|can) .+ (?:fit|work with))\b", text):
        return "compatibility"
    if re.search(r"\b(?:recommend|replacement|looking for|what (?:will|would) fit|which .* fits)\b", text):
        return "recommendation"
    if re.search(r"\b(?:what is|what are|difference between|how (?:to|do i) (?:install|fit)|"
                 r"does .* mean|compatible|compatibility|universal|(?:do|should) i need a slotted)\b", text):
        return "knowledge"
    if re.search(r"\b(?:leak\w*|drip\w*|running|blocked|weak spray|limescale|clean\w*|maintenance)\b", text):
        return "troubleshooting"
    return "conversation"


def retrieve_knowledge(text, intent, category=""):
    """Rank short reviewed passages with term overlap and a category-specific guide."""
    latest = text.casefold()
    words = set(re.findall(r"[a-z]+", latest))
    if intent == "troubleshooting":
        if reports_leak(latest):
            if re.search(JOINT, latest) and ("hose" in words or "hose" in category):
                location_known = bool(re.search(
                    r"\bbetween (?:the )?(?:handheld )?(?:shower ?head|handset|hand[ -]?shower) and (?:the )?hose\b|"
                    r"\b(?:shower ?head|handset|hand[ -]?shower)\b.{0,45}\b(?:connects?|joins?|screws?) (?:to|onto) (?:the )?(?:shower )?hose\b|"
                    r"\b(?:handset|hand[ -]?shower|shower ?head|wall|outlet|mixer|tap)"
                    r"[ -](?:end|side|connection|joint)\b|"
                    r"\b(?:at|from) (?:the )?(?:handset|hand[ -]?shower|shower ?head|wall|outlet|mixer|tap)\b",
                    latest, re.I
                ))
                followup = ("Does it leak only while the shower is running?" if location_known else
                            "Is the leak at the handset end or the wall end?")
                return ("Some hand-shower hose connections use a model-specific sealing washer. A leak at the joint "
                        f"doesn’t establish that the hose or washer needs replacing. {followup}",
                        "hansgrohe hose connection instructions")
            return None
        if not (words & {"toilet", "cistern", "flapper", "flush", "refilling", "overflow"}):
            if not re.search(r"\b(?:weak spray|low flow|limescale|blocked nozzles?|clogged nozzles?|clean\w*)\b", latest):
                return None
    if intent == "measurement" and re.search(JOINT, latest):
        return connection_guidance()
    if intent == "measurement" and not (words & {"thread", "pitch", "bsp", "bspp", "bspt", "npt", "convert"}):
        _, categories = search_terms(category or text, [])
        if categories and (guide := GUIDES.get(categories[0])):
            return guide
    pool = [(len(words & set(tags.split())), answer, source)
            for route, tags, answer, source in DOCUMENTS if route == intent]
    if intent == "measurement" and not words.intersection(
        {"thread", "pitch", "bsp", "bspp", "bspt", "npt", "convert", "inch", "inches", "cm", "mm"}
    ):
        return None
    best = max(pool, key=lambda item: item[0], default=(0, "", ""))
    return (best[1], best[2]) if best[0] >= 2 or (
        best[0] and intent == "measurement"
    ) else None


def knowledge_reply(text, intent, category=""):
    if intent == "human":
        return ("I can help you prepare the details for a human adviser. Please share the part type, "
                "any model markings and what you need to check.", None)
    if intent == "measurement" and re.search(r"\bconvert\b|\b(?:in|to) (?:mm|cm|inches|millimetres|centimetres)\b", text, re.I):
        hit = re.search(MEASURE, text, re.I)
        if hit:
            try:
                mm = to_mm(hit["number"], hit["unit"])
                return f"That measurement is {mm:.10g} mm ({mm / 10:.10g} cm, {mm / 25.4:.10g} in).", "NIST length units"
            except (ValueError, ZeroDivisionError):
                pass
    found = retrieve_knowledge(text, intent, category)
    if found:
        return found
    if intent == "measurement":
        return "Which part are you measuring? If a marking is accessible, its model number can help find the fitting drawing.", None
    if intent == "troubleshooting" and reports_leak(text):
        if re.search(r"\b(?:under(?:neath)?|below) (?:the |my )?(?:sink|basin)\b", text, re.I):
            return "I can’t confirm what’s leaking yet. Does water appear only when the basin drains?", None
        return "I can’t confirm the cause of the leak yet. Where exactly does the water first appear?", None
    return "I don’t have verified guidance for that specific question. Could you share the fixture type or model?", None
