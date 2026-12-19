"""Round 3 step A: scrub v3 — complete party lexicon, DELETE matches (no placeholder).

Lexicon built from every party abbreviation/name in
all_transcripts_de_cleaned.parquet + member_party_history, plus the task list.
Patterns are applied in order (counts are sequential):
  1. compounds/phrases  ("SVP-Fraktion", "Fraktion der SVP", "die Grünen", ...)
  2. full party names   (exact phrases from the data)
  3. noun stems         (Sozialdemokrat*, Volkspartei, Grünliberal*, ...)
  4. abbreviations      (word-boundary, case variants as listed)
  5. "Grüne" as party noun (see GRUNE RULE below)
Variant B additionally deletes all MP surnames (member_party_history LastName).

GRUNE RULE: delete capitalized "Grünen" (plural noun, the party) anywhere;
delete capitalized "Grüne" unless it is sentence-initial and followed by a
capitalized noun (adjective use, e.g. "Grüne Wirtschaft"). Lowercase
adjectival forms ("grüne Wirtschaft", "grüner Strom") are never touched.
Political terms Linke/Rechte/bürgerlich are deliberately KEPT (frequencies
reported separately).
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import polars as pl

OUT = Path(__file__).resolve().parent
BOUND_L = r"(?<![0-9A-Za-zÄÖÜäöü])"
BOUND_R = r"(?![0-9A-Za-zÄÖÜäöü])"

ABBR_SURFACE = [
    "SVP", "SP", "SPS", "CVP", "FDP-Liberale", "FDP", "GPS", "GLP", "glp", "BDP", "EVP",
    "EDU", "Lega", "MCG", "MCR", "PdA", "AL", "Al", "BastA", "GB", "CSP", "CSPO", "csp-ow",
    "LDP", "LPS", "SD", "M-E", "GLiZ", "AdG", "SLB", "GRÜNE",
]
EXTRA_ABBR = [a.upper() for a in ABBR_SURFACE if a.isalpha()]  # Grüne/Grünen handled only by the noun rule
NOUN_STEMS = [
    r"Sozialdemokrat\w*", r"Volkspartei", r"Grünliberal\w*", r"Freisinn\w*",
    r"Christlichdemokrat\w*", r"Christlichsozial\w*", r"Bürgerlich-Demokratische\w*",
    r"Evangelische Volkspartei", r"Schweizer Demokraten", r"Lega dei Ticinesi",
    r"Die Mitte", r"Grüne Partei der Schweiz", r"Liberale Partei der Schweiz",
    r"Liberal-Demokratische Partei", r"Eidgenössisch-Demokratische Union",
]
COMMON_WORD_SURNAMES = {
    "keller", "müller", "schmidt", "schneider", "fischer", "becker", "hoffmann", "schulz",
    "koch", "richter", "klein", "wolf", "schröder", "schroder", "neumann", "schwarz",
    "stamm", "meier", "mann", "huber", "kaiser", "fuchs", "peters", "lang", "schmitt",
    "aebersold", "brand", "brandt", "fehr", "frey", "gross", "groß", "haas", "hess",
    "kämpf", "limacher", "ritter", "sommer", "studer", "wagner", "walter", "weber", "zimmer",
}


def build_patterns(full_names: list[str]):
    abbr_alt = "|".join(re.escape(a) for a in sorted(set(ABBR_SURFACE + EXTRA_ABBR), key=len, reverse=True))
    name_alt = "|".join(re.escape(n) for n in sorted(set(full_names), key=len, reverse=True))
    stems_alt = "|".join(f"(?:{s})" for s in NOUN_STEMS)
    patterns = [
        ("compound_abbr_fraktion", re.compile(BOUND_L + rf"(?:{abbr_alt})-Fraktion" + BOUND_R)),
        ("phrase_fraktion_der_abbr", re.compile(r"Fraktion (?:der|des|dem|den) " + rf"(?:{abbr_alt})" + BOUND_R)),
        ("phrase_gruene_fraktion", re.compile(r"\b[Gg]rüne[nmrs]? Fraktion\b")),
        ("phrase_adj_fraktion", re.compile(r"\b(?:[Ss]ozialdemokratische|[Ff]reisinnige|[Cc]hristlichdemokratische|[Ee]vangelische) Fraktion\b")),
        ("phrase_die_gruenen", re.compile(r"\b(?:die|der|den|dem|des|wir|unsere|unseren) Grünen\b")),
        ("full_name", re.compile(BOUND_L + rf"(?:{name_alt})" + BOUND_R) if name_alt else None),
        ("noun_stem", re.compile(BOUND_L + rf"(?:{stems_alt})" + BOUND_R)),
        ("abbreviation", re.compile(BOUND_L + rf"(?:{abbr_alt})" + BOUND_R)),
    ]
    return [(n, p) for n, p in patterns if p is not None]


def _grune_repl(m):
    # Keep sentence-initial "Grüne" + Capitalized-noun (adjective use).
    start = m.start()
    prefix = m.string[:start]
    sentence_initial = (prefix.strip() == "") or (prefix.rstrip()[-1:] in ".!?")
    rest = m.string[m.end():]
    nxt = re.match(r"\s+([A-ZÄÖÜ][a-zäöüß]+)", rest)
    word = m.group(0)
    if word == "Grüne" and sentence_initial and nxt:
        return word
    return ""


GRUENE_RE = re.compile(BOUND_L + r"(?:Grünen|Grüne)" + BOUND_R)


def collapse_ws(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"\s+([.,;:!?])", r"\1", text).strip()


def scrub_text(text: str, patterns, surname_re=None):
    counts = {}
    out = text
    for name, pat in patterns:
        out, n = pat.subn("", out)
        counts[name] = n
    counts["gruene_noun"] = sum(1 for m in GRUENE_RE.finditer(out) if _grune_repl(m) == "")
    out = GRUENE_RE.sub(_grune_repl, out)
    if surname_re is not None:
        out, n = surname_re.subn("", out)
        counts["surname_B"] = n
    return collapse_ws(out), counts


def load_lexicon_data():
    root = Path(__file__).resolve().parents[2]
    cleaned = pl.read_parquet(root / "parlament_data/all_transcripts_de_cleaned.parquet", columns=["MemberPartyName"])
    names = {n.strip() for n in cleaned.get_column("MemberPartyName").drop_nulls().unique().to_list() if n and len(n.strip()) >= 4 and n.strip() != "parteilos"}
    hist = pl.read_parquet(root / "parlament_data/member_party_history_2000_2025_de.parquet")
    names |= {n.strip() for n in hist.get_column("PartyName").drop_nulls().unique().to_list() if n and len(n.strip()) >= 4 and n.strip() != "parteilos"}
    surnames = sorted({s.strip() for s in hist.get_column("LastName").drop_nulls().unique().to_list() if len(s.strip()) >= 3})
    return sorted(names), surnames


def surname_regex(surnames):
    alt = "|".join(re.escape(s) for s in sorted(surnames, key=len, reverse=True))
    return re.compile(BOUND_L + rf"(?:{alt})" + BOUND_R)

UNIT_TESTS = [
    ("Die SVP-Fraktion unterstützt den Antrag.", None, "SVP-Fraktion"),
    ("Die SP-Initiative wurde eingereicht.", None, "SP-Initiative"),
    ("Die Fraktion der SVP stimmt zu.", None, "SVP"),
    ("Die Grünen fordern mehr Klimaschutz.", None, "Grünen"),
    ("Wir Grünen sehen das anders.", None, "Grünen"),
    ("Die Grüne Fraktion beantragt Ablehnung.", None, "Grüne Fraktion"),
    ("Grüne Wirtschaft ist wichtig für die Schweiz.", "Grüne Wirtschaft", None),
    ("Grüne Energie ist notwendig.", "Grüne Energie", None),
    ("Wir brauchen grüne Energie und grüneren Strom.", "grüne Energie", None),
    ("Grüner Strom ist das Ziel.", "Grüner Strom", None),
    ("Die Sozialdemokratische Partei der Schweiz fordert.", None, "Sozialdemokratische"),
    ("Die Sozialdemokraten stimmen zu.", None, "Sozialdemokraten"),
    ("Die Schweizerische Volkspartei lehnt ab.", None, "Volkspartei"),
    ("Die Volkspartei hat gewonnen.", None, "Volkspartei"),
    ("Die Christlichdemokratische Volkspartei spricht.", None, "Christlichdemokratische"),
    ("Die Freisinnigen haben die Mehrheit.", None, "Freisinnigen"),
    ("Die Grünliberale Partei stimmt zu.", None, "Grünliberale"),
    ("Die Mitte unterstützt den Antrag.", None, "Mitte"),
    ("Im Namen der SP beantrage ich Ablehnung.", None, "SP"),
    ("Die FDP-Liberale Fraktion spricht.", None, "FDP"),
    ("Die GPS fordert.", None, "GPS"),
    ("Die glp fordert.", None, "glp"),
    ("Die GLP fordert.", None, "GLP"),
    ("Die Al kritisiert die Vorlage.", None, "Al"),
    ("Allein geht es nicht weiter.", "Allein", None),
    ("Das ist ein Spezialfall.", "Spezialfall", None),
    ("Die Linke fordert mehr.", "Linke", None),
    ("Die Rechte lehnt ab.", "Rechte", None),
    ("Das ist bürgerlich gedacht.", "bürgerlich", None),
    ("Die Bürgerlich-Demokratische Partei spricht.", None, "Bürgerlich-Demokratische"),
    ("Die EVP unterstützt.", None, "EVP"),
    ("Die Lega dei Ticinesi spricht.", None, "Lega"),
    ("Der Kanton Schaffhausen antwortet.", "Schaffhausen", None),
    ("Herr Blocher sagt dazu.", "Blocher", None),
    ("Die Grüne Partei der Schweiz fordert.", None, "Grüne Partei"),
    ("Der Grünen Fraktion gehört er an.", None, "Grünen Fraktion"),
    ("Die Meinung der Grünen ist bekannt.", None, "Grünen"),
    ("Grüne ist eine Partei mit Geschichte.", None, "Grüne"),
    ("Die M-E unterstützt den Antrag.", None, "M-E"),
    ("Frau Keller spricht über Keller und Wein.", "Keller", None),
    ("Eine grüne Wirtschaft braucht Regeln.", "grüne Wirtschaft", None),
    ("Die grüne Fraktion stimmt dem Antrag zu.", None, "grüne Fraktion"),
    ("Im Namen der grünen Fraktion spreche ich.", None, "grünen Fraktion"),
    ("Die sozialdemokratische Fraktion lehnt ab.", None, "sozialdemokratische Fraktion"),
]


def run_unit_tests(patterns, surnames):
    sre = surname_regex(surnames)
    failures = []
    for text, must, must_not in UNIT_TESTS:
        out, _ = scrub_text(text, patterns)
        if must and must not in out:
            failures.append((text, out, f"missing {must!r}"))
        if must_not and must_not in out:
            failures.append((text, out, f"still contains {must_not!r}"))
    outB, _ = scrub_text("Herr Blocher und Frau Keller sprechen.", patterns, sre)
    if "Blocher" in outB or "Keller" in outB:
        failures.append(("surname B", outB, "surnames not deleted in variant B"))
    print(f"unit tests: {len(UNIT_TESTS) + 1} cases, {len(failures)} failures")
    for f in failures:
        print("FAIL:", f)
    assert not failures
    return len(UNIT_TESTS) + 1


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    full_names, surnames = load_lexicon_data()
    patterns = build_patterns(full_names)
    n_tests = run_unit_tests(patterns, surnames)
    df = pl.read_parquet(root / "diagnostics/prepared_30k.parquet", columns=["ID", "Text", "label"])
    sre = surname_regex(surnames)
    texts_a, texts_b = [], []
    agg = Counter(); agg_b_extra = Counter(); changed = Counter(); changed_b = Counter()
    surnames_by_common = {}
    for text, lab in zip(df.get_column("Text").to_list(), df.get_column("label").to_list()):
        a, counts = scrub_text(text, patterns)
        texts_a.append(a); agg.update(counts)
        if a != text:
            changed[lab] += 1
        b, counts_b = scrub_text(text, patterns, sre)
        texts_b.append(b)
        extra = counts_b.get("surname_B", 0); agg_b_extra["surname_B"] += extra
        if b != a:
            changed_b[lab] += 1
    # frequency of kept political terms in RAW text by label
    kept_terms = {}
    for term in ("Linke", "Rechte", "bürgerlich"):
        pat = re.compile(rf"(?<![0-9A-Za-zÄÖÜäöü]){re.escape(term)}(?![0-9A-Za-zÄÖÜäöü])")
        kept_terms[term] = {lab: int(sum(len(pat.findall(t)) for t, l in zip(df.get_column("Text").to_list(), df.get_column("label").to_list()) if l == lab)) for lab in ("left", "right")}
    # top remaining capitalized tokens per label (variant A)
    top_tokens = {}
    for lab in ("left", "right"):
        c = Counter()
        for t, l in zip(texts_a, df.get_column("label").to_list()):
            if l == lab:
                c.update(re.findall(r"\b[A-ZÄÖÜ][a-zäöüß]{2,}\b", t))
        top_tokens[lab] = [f"{tok}:{n}" for tok, n in c.most_common(30)]
    common_flagged = sorted({s for s in surnames if s.lower() in COMMON_WORD_SURNAMES})
    report = {
        "unit_tests_passed": n_tests, "full_names_in_lexicon": len(full_names), "n_surnames_B": len(surnames),
        "matches_per_pattern_A": dict(agg), "surname_matches_B": int(agg_b_extra["surname_B"]),
        "texts_changed_A": {k: int(v) for k, v in changed.items()}, "texts_changed_B_vs_A": {k: int(v) for k, v in changed_b.items()},
        "kept_terms_freq_by_label": kept_terms, "common_word_surnames_flagged": common_flagged,
        "top30_remaining_capitalized_tokens_A": top_tokens,
    }
    (OUT / "scrub_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    pl.DataFrame({"ID": df.get_column("ID"), "text_v3a": texts_a, "text_v3b": texts_b}).write_parquet(OUT / "scrubbed_v3_texts.parquet")
    print(json.dumps({k: report[k] for k in ("unit_tests_passed", "matches_per_pattern_A", "surname_matches_B", "texts_changed_A", "texts_changed_B_vs_A", "kept_terms_freq_by_label", "common_word_surnames_flagged")}, indent=2, ensure_ascii=False))
    print("top tokens left:", top_tokens["left"][:15])
    print("top tokens right:", top_tokens["right"][:15])
    print("wrote scrubbed_v3_texts.parquet + scrub_report.json")


if __name__ == "__main__":
    main()
