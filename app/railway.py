"""Railway asset & defect template (Indian Railways terminology).

Each class: name, group, colour, AI prompts, preferred shape, defect flag, selected-by-default flag, drawing hint.

* Names are short, standard Indian Railways terms – they become the label names of the trained model.
* Prompts: several descriptions separated by " | ". The zero-shot detector averages them (prompt ensemble),
  which is much more stable than a single word.
* Shapes: "box", "polygon" (areas) or "line" (long thin parts – drawn as a centre line, saved as a polygon).
* ALIASES map old template names and common hand-made names (sleeper, electric_pole, …) to the standard name,
  so older projects and models keep working.
"""
from __future__ import annotations

GROUPS = [
    # name,                 colour,    icon
    ("Rails",               "#94A3B8", "vector-line"),
    ("Sleepers",            "#6366F1", "view-sequential-outline"),
    ("Ballast",             "#A16207", "dots-hexagon"),
    ("Fasteners & Clips",   "#22D3EE", "paperclip"),
    ("Points & Crossings",  "#A855F7", "call-split"),
    ("OHE",                 "#F59E0B", "transmission-tower"),
    ("Signals",             "#10B981", "traffic-light-outline"),
    ("Track-side",          "#3B82F6", "sign-direction"),
    ("Defects",             "#EF4444", "alert-octagon-outline"),
]
GROUP_COLOR = {g: c for g, c, _ in GROUPS}
GROUP_ICON = {g: i for g, _, i in GROUPS}
GROUP_CODE = {"Rails": "RAIL", "Sleepers": "SLP", "Ballast": "BAL", "Fasteners & Clips": "FST",
              "Points & Crossings": "P&C", "OHE": "OHE", "Signals": "SIG", "Track-side": "TSD",
              "Defects": "DEF", "Other": "OBJ"}

SHAPE_NAMES = {"box": "Box", "polygon": "Polygon", "line": "Line"}

# name, group, colour, AI prompts, shape, defect, default-selected, how to draw it
CLASSES = [
    # ---------------------------------------------------------------- Rails
    ("Rail", "Rails", "#CBD5E1",
     "steel railway rail | train track rail | rail line on sleepers", "line", False, True,
     "Each running rail separately. Line tool: click along the rail head from near to far, Enter to finish."),
    ("Fish plate joint", "Rails", "#94A3B8",
     "rail joint with fish plate and bolts | steel plate bolted to the side of a rail", "box", False, True,
     "Box around both fish plates and the bolts at a rail joint."),
    ("Welded joint", "Rails", "#64748B",
     "welded rail joint | thermit weld collar on a rail", "box", False, False,
     "Small box around the weld collar on the rail."),
    ("Insulated rail joint", "Rails", "#475569",
     "glued insulated rail joint | rail joint with insulating plates", "box", False, False,
     "Box around the glued (insulated) joint plates."),
    # ------------------------------------------------------------- Sleepers
    ("PSC sleeper", "Sleepers", "#6366F1",
     "concrete railway sleeper | concrete railroad tie | grey concrete beam under rails", "box", False, True,
     "One box per sleeper, from one end to the other end, only the visible top. Do not merge two sleepers."),
    ("Wooden sleeper", "Sleepers", "#818CF8",
     "wooden railway sleeper | timber railroad tie", "box", False, False,
     "One box per timber sleeper."),
    ("Steel sleeper", "Sleepers", "#4F46E5",
     "steel railway sleeper | metal railroad tie", "box", False, False,
     "One box per steel / CST-9 sleeper."),
    # -------------------------------------------------------------- Ballast
    ("Ballast bed", "Ballast", "#A16207",
     "railway ballast stones | crushed stone track bed | grey gravel between sleepers", "polygon", False, True,
     "Polygon around the stone bed under and between the sleepers."),
    ("Ballast shoulder", "Ballast", "#CA8A04",
     "ballast shoulder slope | gravel slope beside railway track", "polygon", False, False,
     "Polygon along the sloped stone edge outside the sleeper ends."),
    # ---------------------------------------------------- Fasteners & clips
    ("ERC clip", "Fasteners & Clips", "#22D3EE",
     "elastic rail clip | metal spring clip holding a rail | pandrol clip", "box", False, True,
     "Tight box around each clip at the rail seat (4 per sleeper). Zoom in (wheel) – they are small."),
    ("GFN liner", "Fasteners & Clips", "#06B6D4",
     "plastic insulating liner under rail clip | black nylon rail liner", "box", False, False,
     "Small box around the liner between clip and rail foot."),
    ("Rubber pad", "Fasteners & Clips", "#0891B2",
     "rubber pad under rail | black rail pad", "box", False, False,
     "Box around the visible edge of the pad under the rail."),
    ("Fish bolt", "Fasteners & Clips", "#67E8F9",
     "bolt and nut on rail joint | fish bolt", "box", False, False,
     "Small box around each bolt head / nut of a fish-plate joint."),
    # --------------------------------------------------- Points & crossings
    ("Tongue rail", "Points & Crossings", "#A855F7",
     "railway switch tongue rail | movable switch rail of turnout", "line", False, True,
     "Line along the thin movable rail of the turnout, from tip to heel."),
    ("Crossing nose", "Points & Crossings", "#C084FC",
     "railway crossing frog | V shaped crossing of a turnout", "box", False, True,
     "Box around the V-shaped crossing (frog) and its wing rails."),
    ("Check rail", "Points & Crossings", "#9333EA",
     "check rail guard rail beside running rail | guard rail", "line", False, False,
     "Line along the guard (check) rail next to the running rail."),
    ("Point machine", "Points & Crossings", "#7E22CE",
     "point machine motor box beside track | electric switch machine", "box", False, True,
     "Box around the machine casing beside the switch."),
    ("Stretcher bar", "Points & Crossings", "#D8B4FE",
     "metal bar connecting the two tongue rails | stretcher bar between rails", "box", False, False,
     "Box along the bar that joins the two tongue rails."),
    # ------------------------------------------------------------------ OHE
    ("OHE mast", "OHE", "#F59E0B",
     "steel electric pole beside railway | overhead line mast | tall metal pole with number plate", "box", False,
     True, "Box from the foundation to the top of the mast (whole visible pole)."),
    ("Mast foundation", "OHE", "#B45309",
     "concrete foundation block of a pole | square concrete base of a mast", "box", False, False,
     "Box around the concrete base block at the bottom of the mast."),
    ("Cantilever", "OHE", "#FBBF24",
     "railway overhead cantilever arm | bracket tube holding overhead wire", "box", False, True,
     "Box around the whole bracket assembly that sticks out from the mast over the track."),
    ("OHE insulator", "OHE", "#FCD34D",
     "ceramic insulator on overhead line | brown porcelain insulator", "box", False, True,
     "Small box around each insulator on the cantilever."),
    ("OHE wire", "OHE", "#FDE68A",
     "overhead contact wire above railway | catenary wire", "line", False, False,
     "Line along the wire. Draw the contact wire and the catenary as separate labels."),
    ("OHE portal", "OHE", "#D97706",
     "steel portal structure across railway tracks | gantry over tracks", "box", False, True,
     "Box around the full portal (both legs and the top beam)."),
    ("Mast number plate", "OHE", "#EAB308",
     "yellow number plate on a pole | km number plate on mast", "box", False, True,
     "Small box around the number plate on the mast."),
    ("Anchor wire", "OHE", "#92400E",
     "diagonal anchor wire to the ground | stay wire of a pole", "line", False, False,
     "Line from the mast to the ground anchor."),
    # -------------------------------------------------------------- Signals
    ("Colour light signal", "Signals", "#10B981",
     "railway signal head with lights | traffic light | signal lamp unit", "box", False, True,
     "Box around the signal head (the box with the lamps), not the whole post."),
    ("Signal post", "Signals", "#34D399",
     "signal pole with ladder | railway signal post", "box", False, True,
     "Box around the full post from ground to top, including the ladder."),
    ("Location box", "Signals", "#059669",
     "grey electrical cabinet beside railway | location box | relay box", "box", False, True,
     "Box around the grey cabinet next to the track."),
    ("Axle counter", "Signals", "#6EE7B7",
     "sensor clamped on rail | axle counter device", "box", False, False,
     "Small box around the sensor fixed on the rail web."),
    # ----------------------------------------------------------- Track-side
    ("Sign board", "Track-side", "#3B82F6",
     "railway sign board | speed board | whistle board | station name board", "box", False, True,
     "Box around the board (and its post if short)."),
    ("Km post", "Track-side", "#60A5FA",
     "concrete kilometre post | gradient post | small marker stone", "box", False, True,
     "Box around the small concrete post."),
    ("LC gate", "Track-side", "#2563EB",
     "level crossing gate | boom barrier", "box", False, False,
     "Box around the gate / boom."),
    ("Cable marker", "Track-side", "#93C5FD",
     "small concrete cable marker block | survey block", "box", False, False,
     "Small box around the marker block."),
    # -------------------------------------------------------------- Defects
    ("Missing ERC clip", "Defects", "#EF4444",
     "empty rail fastening without clip | missing rail clip", "box", True, True,
     "Box around the rail seat where the clip should be but is missing."),
    ("Cracked sleeper", "Defects", "#DC2626",
     "cracked concrete sleeper | broken railway sleeper", "box", True, True,
     "Box around the whole damaged sleeper."),
    ("Ballast deficiency", "Defects", "#F87171",
     "missing ballast stones | bare ground between sleepers", "polygon", True, True,
     "Polygon around the area where stones are low or missing."),
    ("Vegetation on track", "Defects", "#84CC16",
     "grass and weeds growing on railway track | plants on ballast", "polygon", True, True,
     "Polygon around the patch of grass / weeds."),
    ("Joint gap", "Defects", "#B91C1C",
     "large gap between two rails | battered rail end", "box", True, False,
     "Small box around the gap between the two rail ends."),
    ("Broken insulator", "Defects", "#F43F5E",
     "broken insulator | cracked porcelain insulator", "box", True, False,
     "Box around the damaged insulator."),
    ("Foreign object", "Defects", "#FB7185",
     "debris on railway track | object lying on track", "box", True, False,
     "Box around the object lying on or near the track."),
]

# old template names + common hand-made names → standard name
ALIASES = {
    # previous template (v1.1 – v1.2.2)
    "rail joint / fish plate": "Fish plate joint", "glued / insulated joint": "Insulated rail joint",
    "sleeper": "PSC sleeper", "steel / cst-9 sleeper": "Steel sleeper", "ballast": "Ballast bed",
    "elastic rail clip (erc)": "ERC clip", "liner / insulator": "GFN liner",
    "tongue rail / switch": "Tongue rail", "crossing / frog": "Crossing nose", "insulator": "OHE insulator",
    "contact / catenary wire": "OHE wire", "ohe portal / gantry": "OHE portal", "anchor / stay wire": "Anchor wire",
    "location / relay box": "Location box", "km / gradient post": "Km post", "level crossing gate": "LC gate",
    "cable route marker": "Cable marker", "missing clip": "Missing ERC clip",
    "broken / cracked sleeper": "Cracked sleeper", "rail joint gap / damage": "Joint gap",
    "foreign object on track": "Foreign object",
    # common hand-made names
    "sleepers": "PSC sleeper", "concrete sleeper": "PSC sleeper", "psc": "PSC sleeper", "tie": "PSC sleeper",
    "electric_pole": "OHE mast", "electric pole": "OHE mast", "pole": "OHE mast", "mast": "OHE mast",
    "ohe pole": "OHE mast", "ohe_mast": "OHE mast", "electric_poles": "OHE mast",
    "signal": "Colour light signal", "signals": "Colour light signal", "signal light": "Colour light signal",
    "rails": "Rail", "track": "Rail", "clip": "ERC clip", "clips": "ERC clip", "erc": "ERC clip",
    "fish plate": "Fish plate joint", "fishplate": "Fish plate joint", "rail joint": "Fish plate joint",
    "wire": "OHE wire", "contact wire": "OHE wire", "catenary": "OHE wire", "board": "Sign board",
    "km stone": "Km post", "box": "Location box", "relay box": "Location box", "point": "Tongue rail",
    "switch": "Tongue rail", "frog": "Crossing nose", "crossing": "Crossing nose", "weed": "Vegetation on track",
    "vegetation": "Vegetation on track", "grass": "Vegetation on track", "foundation": "Mast foundation",
}

KEYWORD_GROUPS = [
    ("Defects", ("missing", "broken", "crack", "defect", "damage", "deficien", "vegetation", "weed", "debris",
                 "foreign", "gap")),
    ("Sleepers", ("sleeper", "railroad tie", "crosstie")),
    ("Fasteners & Clips", ("clip", "fasten", "erc", "pandrol", "liner", "pad", "bolt")),
    ("Points & Crossings", ("tongue", "switch", "crossing", "frog", "point", "turnout", "stretcher", "check rail")),
    ("OHE", ("ohe", "mast", "pole", "cantilever", "insulator", "catenary", "contact wire", "portal", "gantry",
             "electric", "overhead", "stay wire", "anchor", "foundation")),
    ("Signals", ("signal", "relay", "location box", "axle")),
    ("Ballast", ("ballast", "gravel")),
    ("Rails", ("rail", "joint", "fish", "weld")),
    ("Track-side", ("board", "sign", "km", "gradient", "marker", "gate", "post")),
]

BY_NAME = {c[0].lower(): c for c in CLASSES}


def standard_name(name: str) -> str | None:
    """Standard template name for a class name (exact, alias or None)."""
    low = name.strip().lower()
    for k in (low, low.replace("_", " "), low.replace("-", " "), low.replace("_", " ").replace("-", " ")):
        if k in BY_NAME:
            return BY_NAME[k][0]
        if k in ALIASES:
            return ALIASES[k]
    return None


def template(name: str) -> dict | None:
    """Template dict for a class name (also resolves aliases)."""
    std = standard_name(name)
    if std is None:
        return None
    n, g, col, prompt, shape, defect, default, hint = BY_NAME[std.lower()]
    return {"name": n, "color": col, "prompt": prompt, "group": g, "shape": shape, "defect": defect, "hint": hint}


def template_class_dicts(names: list[str] | None = None) -> list[dict]:
    """Class dicts for the project, optionally filtered by name."""
    out = []
    for n, g, col, prompt, shape, defect, default, hint in CLASSES:
        if names is not None and n not in names:
            continue
        out.append({"name": n, "color": col, "prompt": prompt, "group": g, "shape": shape, "defect": defect,
                    "hint": hint})
    return out


def rename_plan(class_names: list[str]) -> list[tuple[int, str, str]]:
    """[(index, old name, standard name)] for project classes whose name is not the standard one."""
    out, taken = [], {n.lower() for n in class_names}
    for i, n in enumerate(class_names):
        std = standard_name(n)
        if std and std != n and (std.lower() not in taken or std.lower() == n.lower()):
            out.append((i, n, std))
            taken.add(std.lower())
    return out


def prompts_of(c: dict) -> list[str]:
    """All AI descriptions of a class (prompt ensemble). Falls back to template prompts and the class name."""
    raw = (c.get("prompt") or "").strip()
    if not raw:
        t = template(c.get("name", ""))
        raw = t["prompt"] if t else ""
    parts = [p.strip() for p in raw.split("|") if p.strip()]
    return parts or [c.get("name", "object").replace("_", " ")]


def shape_of(c: dict) -> str:
    s = c.get("shape")
    t = template(c.get("name", ""))
    if t and t["shape"] == "line":
        # rails / wires are lines, also when the class was added by hand as a box or polygon
        # (only a polygon "track" class – the track area – stays an area)
        low = c.get("name", "").lower()
        if s in (None, "", "box", "line") or ("rail" in low or "wire" in low):
            return "line"
    if s in SHAPE_NAMES:
        return s
    return t["shape"] if t else "box"


def hint_of(c: dict) -> str:
    if c.get("hint"):
        return c["hint"]
    t = template(c.get("name", ""))
    return t["hint"] if t else ""


def infer_group(name: str) -> str:
    t = template(name)
    if t:
        return t["group"]
    low = name.lower().replace("_", " ")
    for g, words in KEYWORD_GROUPS:
        if any(w in low for w in words):
            return g
    return "Other"


def class_group(c: dict) -> str:
    return c.get("group") or infer_group(c.get("name", ""))


def is_defect(c: dict) -> bool:
    if "defect" in c:
        return bool(c["defect"])
    return class_group(c) == "Defects"


def asset_code(c: dict) -> str:
    return "DEF" if is_defect(c) else GROUP_CODE.get(class_group(c), "OBJ")
