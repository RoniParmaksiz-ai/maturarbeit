"""Round 4 step A: normalization variants applied after scrub v3B.

N1 gender-inclusive forms:
  paired forms ("Bürgerinnen und Bürger", "Kolleginnen und Kollegen", ...)
  collapsed to the masculine form as written; Binnen-I/star/colon/slash forms
  (BürgerInnen, Bürger*innen, Bürger:innen, Bürger/-innen) mapped to base;
  capitalized nouns ending -innen -> masculine plural candidate, -in ->
  singular candidate, ONLY if that candidate exists in the corpus vocabulary
  of capitalized tokens (built from the raw corpus). Lowercase adjectival
  forms (grüne Wirtschaft) and never-touch words (beginnen, gewinnen, innen,
  drinnen, Spinnen, Frauen, ...) are untouched.
N2 forms of address: salutation phrases and standalone Frau/Herr/Herren/Damen
  deleted (capitalized forms; phrases first, then standalone tokens).
N3 = N2 then N1 (address phrases containing Kolleginnen are removed before
  the gender collapse sees them).
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import polars as pl

OUT = Path(__file__).resolve().parent
# Corpus vocabulary alone cannot distinguish feminine nouns from homographs.
# These common false positives were identified by inspecting actual mappings;
# this list is not exhaustive, so results require a manual mapping audit.
NEVER_TOUCH = {"beginnen", "gewinnen", "innen", "drinnen", "spinnen", "frauen", "beginn", "gewinn", "spinne", "allein", "benzin", "klein", "armin", "gestein", "hierin", "benin", "perin", "frein"}
CAP_TOKEN_RE = re.compile(r"[A-ZÄÖÜ][a-zäöüß\-]+(?:\*innen|:innen|/-innen|/innen|Innen|innen)?")


def build_vocab(texts, min_count=3):
    c = Counter()
    for t in texts:
        c.update(re.findall(r"\b[A-ZÄÖÜ][a-zäöüß]+\b", t))
    return {w for w, n in c.items() if n >= min_count}


def _candidates(word):
    """Masculine candidates for a feminine form (plural -innen or singular -in)."""
    if word.endswith("innen") and len(word) > 6:
        stem = word[:-5]
        irregular = [stem[:-4] + "Ärzte"] if stem.endswith("Ärzt") else []
        return irregular + [stem + "en", stem + "e", stem]
    if word.endswith("in") and len(word) > 4 and not word.endswith("innen"):
        stem = word[:-2]
        irregular = []
        for feminine, masculine in (("rät", "rat"), ("anwält", "anwalt"), ("Ärzt", "Arzt")):
            if stem.endswith(feminine):
                irregular.append(stem[:-len(feminine)] + masculine)
        return irregular + [stem, stem + "e"]
    return []


def _base_candidate(word, vocab):
    for cand in _candidates(word):
        if cand in vocab:
            return cand
    return None

PAIR1_RE = re.compile(r"\b([A-ZÄÖÜ][a-zäöüß]*?)innen\s+und\s+(\1(?:en|e)?)\b")
PAIR2_RE = re.compile(r"\b([A-ZÄÖÜ][a-zäöüß]*?)\s+und\s+\1innen\b")
TOKEN_RE = re.compile(r"[A-ZÄÖÜ][A-Za-zÄÖÜäöüß]*(?:\*innen|:innen|/-innen|/innen|Innen|innen)?")


def normalize_n1(text, vocab, counter=None):
    def _pair_repl_masc_present(m):
        out = m.group(2)
        if counter is not None:
            counter[m.group(0)] += 1
        return out
    text = PAIR1_RE.sub(_pair_repl_masc_present, text)
    text = PAIR2_RE.sub(lambda m: (counter.__setitem__(m.group(0), counter.get(m.group(0), 0) + 1) or m.group(1)) if counter is not None else m.group(1), text)

    def _tok_repl(m):
        tok = m.group(0)
        low = tok.lower()
        if low in NEVER_TOUCH:
            return tok
        # Binnen-I / star / colon / slash forms: split at first separator
        _seps = [tok.find(c) for c in "*:/" if tok.find(c) >= 0]
        sep_at = min(_seps) if _seps else None
        if sep_at is not None:
            stem = tok[:sep_at].rstrip("-")
            cand = _base_candidate(stem + "en", vocab) or _base_candidate(stem + "innen", vocab) or (stem if stem in vocab else None) or (stem + "en" if stem + "en" in vocab else None)
            if cand and counter is not None:
                counter[tok] += 1
            return cand or tok
        if tok.endswith("Innen") and len(tok) > 6:
            base = tok[:-5]
            cand = _base_candidate(base + "innen", vocab)
            if cand and counter is not None:
                counter[tok] += 1
            return cand or tok
        cand = _base_candidate(tok, vocab)
        if cand and cand != tok:
            if counter is not None:
                counter[tok] += 1
            return cand
        return tok

    text = TOKEN_RE.sub(_tok_repl, text)
    text = re.sub(r"\b([A-ZÄÖÜ][a-zäöüß]+) und \1\b", r"\1", text)
    return text


ADDRESS_PHRASE_RE = re.compile(
    r"\b(?:meine\s+)?(?:geschätzte|liebe|verehrte)(?:\s+[A-Za-zÄÖÜäöü]+)?\s+(?:Damen und Herren|Kolleginnen und Kollegen|Kollegen und Kolleginnen)\b"
    r"|\b(?:geschätzte|geschätzter|liebe|lieber|verehrte|verehrter) (?:Kolleginnen|Kollegen|Kollegin|Kollege)\b"
    r"|\b(?:Herr|Frau) (?:Präsidentin|Präsident|Vizepräsidentin|Vizepräsident|Bundesrätin|Bundesrat)\b"
    r"|\b(?:Herr|Frau) Kolleg(?:e|in)(?:\s+(?-i:[A-ZÄÖÜ][a-zäöüß]+))?\b"
    r"|\b(?:Herr|Frau) (?:Bundesammann|Ständerat|Nationalrat)\b",
    re.IGNORECASE,
)
ADDRESS_TOKEN_RE = re.compile(r"\b(?:Frau|Herr|Herren|Damen)\b")


def normalize_n2(text, counter=None):
    text, n1 = ADDRESS_PHRASE_RE.subn("", text)
    text, n2 = ADDRESS_TOKEN_RE.subn("", text)
    if counter is not None:
        counter["__address_phrase__"] += n1
        counter["__address_token__"] += n2
    return re.sub(r"\s+", " ", text).strip() if (n1 or n2) else text


def normalize(text, variant, vocab, counter=None):
    if variant == "n1":
        return normalize_n1(text, vocab, counter)
    if variant == "n2":
        return normalize_n2(text, counter)
    if variant == "n3":
        return normalize_n1(normalize_n2(text, counter), vocab, counter)
    raise ValueError(variant)

N1_TESTS = [
    ("Bürgerinnen und Bürger sind gefragt.", "Bürger sind", "Bürgerinnen"),
    ("Bürger und Bürgerinnen sind gefragt.", "Bürger sind", "Bürgerinnen"),
    ("Kolleginnen und Kollegen, bitte Ruhe.", "Kollegen, bitte", "Kolleginnen"),
    ("Kollegen und Kolleginnen, bitte Ruhe.", "Kollegen, bitte", "Kolleginnen"),
    ("Die BürgerInnen sind gefragt.", "Bürger sind", "BürgerInnen"),
    ("Die Bürger*innen sind gefragt.", "Bürger sind", "*innen"),
    ("Die Bürger:innen sind gefragt.", "Bürger sind", ":innen"),
    ("Die Bürger/-innen sind gefragt.", "Bürger sind", "/-innen"),
    ("Die Konsumentinnen profitieren.", "Konsumenten profitieren", "Konsumentinnen"),
    ("Die Bürgerin spricht.", "Die Bürger spricht", "Bürgerin"),
    ("Die Kollegin spricht.", "Die Kollege spricht", "Kollegin"),
    ("Die Studentinnen lernen.", "Studenten lernen", "Studentinnen"),
    ("Die Lehrerinnen unterrichten.", "Lehrer unterrichten", "Lehrerinnen"),
    ("Die Bürgerinnen und Bürgerinnen sind da.", "Bürger sind", "Bürgerinnen"),
    ("Beginnen wir mit der Debatte.", "Beginnen wir", None),
    ("Gewinnen ist das Ziel.", "Gewinnen ist", None),
    ("Innen ist es dunkel.", "Innen ist", None),
    ("Drinnen ist es warm.", "Drinnen ist", None),
    ("Die Spinnen klettern.", "Spinnen", None),
    ("Die Frauen sprechen heute.", "Frauen sprechen", None),
    ("Grüne Wirtschaft ist wichtig.", "Grüne Wirtschaft", None),
    ("Grüner Strom ist das Ziel.", "Grüner Strom", None),
    ("Der Bürger spricht.", "Der Bürger spricht", None),
    ("Die Konsumenten profitieren.", "Konsumenten profitieren", None),
    ("Der Spinner dreht sich.", "Spinner dreht", None),
    ("Die Wählerinnen entscheiden.", "Wähler entscheiden", "Wählerinnen"),
    ("Frau und Herr sind anwesend.", "Frau und Herr", None),
    ("Benzin wird teurer.", "Benzin wird", None),
    ("Klein und Gross sind Wörter.", "Klein und Gross", None),
    ("Das Gestein ist hart.", "Gestein ist", None),
    ("Die Ärztin spricht.", "Arzt spricht", "Ärztin"),
    ("Die Freundin kommt.", "Freund kommt", "Freundin"),
    ("Die Bundesrätin spricht.", "Bundesrat spricht", "Bundesrätin"),
]
N2_TESTS = [
    ("Herr Präsident, ich bitte um Ruhe.", None, "Präsident"),
    ("Frau Präsidentin, wir stimmen ab.", None, "Präsidentin"),
    ("Frau Bundesrätin, Ihre Antwort bitte.", None, "Bundesrätin"),
    ("Herr Bundesrat, Ihre Antwort bitte.", None, "Bundesrat"),
    ("Geschätzte Kolleginnen und Kollegen, willkommen.", None, "Kolleginnen"),
    ("Liebe Kolleginnen und Kollegen, willkommen.", None, "Kolleginnen"),
    ("Meine Damen und Herren, bitte Platz zu nehmen.", None, "Damen"),
    ("Herr Kollege Müller hat das Wort.", None, "Müller"),
    ("Frau Kollegin Schmidt hat das Wort.", None, "Schmidt"),
    ("Die Frau spricht jetzt.", "Die spricht", "Frau"),
    ("Der Herr spricht jetzt.", "Der spricht", "Herr"),
    ("Die Herren stimmen zu.", "Die stimmen", "Herren"),
    ("Die Damen stimmen zu.", "Die stimmen", "Damen"),
    ("Der Bundesrat entscheidet heute.", "Bundesrat entscheidet", None),
    ("Die Präsidentin spricht jetzt.", "Präsidentin spricht", None),
    ("Herrlich ist der Tag.", "Herrlich ist", None),
    ("Das Herrenhaus tagt heute.", "Herrenhaus tagt", None),
    ("frau und herr sind da.", "frau und herr", None),
    ("Die Kommission berät den Antrag.", "Kommission berät", None),
    ("Herr Bundeskanzler spricht.", "spricht", "Herr"),
    ("Herr Vizepräsident, bitte.", "bitte", "Vizepräsident"),
    ("Frau Vizepräsidentin, bitte.", "bitte", "Vizepräsidentin"),
    ("Herr Bundesammann, bitte.", "bitte", "Bundesammann"),
    ("Das Damenfussballteam spielt.", "Damenfussballteam", None),
    ("Der Präsident spricht.", "Präsident spricht", None),
    ("Geschätzte Kollegin, ich frage Sie.", "ich frage Sie", "Kollegin"),
    ("Geschätzter Kollege, ich frage Sie.", "ich frage Sie", "Kollege"),
    ("Liebe Kolleginnen, liebe Kollegen, wir stimmen ab.", "wir stimmen ab", "Kolleginnen"),
    ("Die geschätzten Kollegen aus Bern sprechen.", "geschätzten Kollegen", None),
]


def run_tests(vocab):
    failures = []
    for text, must, must_not in N1_TESTS:
        out = normalize_n1(text, vocab)
        if must and must not in out:
            failures.append(("N1", text, out, f"missing {must!r}"))
        if must_not and must_not in out:
            failures.append(("N1", text, out, f"still contains {must_not!r}"))
    for text, must, must_not in N2_TESTS:
        out = normalize_n2(text)
        if must and must not in out:
            failures.append(("N2", text, out, f"missing {must!r}"))
        if must_not and must_not in out:
            failures.append(("N2", text, out, f"still contains {must_not!r}"))
    # Independent expected-output assertions for N3, including no-change
    # examples. The Frau/Herr case intentionally changes under N2.
    n3_count = 0
    for text, must, must_not in N1_TESTS:
        if text == "Frau und Herr sind anwesend.":
            continue
        n3_count += 1
        out = normalize(text, "n3", vocab)
        if must and must not in out:
            failures.append(("N3", text, out, f"missing {must!r}"))
        if must_not and must_not in out:
            failures.append(("N3", text, out, f"still contains {must_not!r}"))
    out = normalize("Geschätzte Kolleginnen und Kollegen, die BürgerInnen sind gefragt, Herr Präsident.", "n3", vocab)
    if "Kolleginnen" in out or "BürgerInnen" in out or "Präsident" in out:
        failures.append(("N3", "combined", out, "residue"))
    print(f"unit tests: N1 {len(N1_TESTS)} cases, N2 {len(N2_TESTS)} cases, N3 {n3_count + 1} cases; failures={len(failures)}")
    for f in failures:
        print("FAIL:", f)
    assert not failures, f"{len(failures)} normalization test failures"
    return len(N1_TESTS) + len(N2_TESTS) + n3_count + 1


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    df = pl.read_parquet(root / "diagnostics/prepared_30k.parquet", columns=["ID", "Text", "label"])
    v3 = pl.read_parquet(root / "diagnostics/round3/scrubbed_v3_texts.parquet")
    assert v3.get_column("ID").to_list() == df.get_column("ID").to_list()
    texts_b = v3.get_column("text_v3b").to_list()
    vocab = build_vocab(df.get_column("Text").to_list())
    n_tests = run_tests(vocab)
    labels = df.get_column("label").to_list()
    out = {"n1": [], "n2": [], "n3": []}; n1_counts, n2_counts = [], []
    agg_n1, agg_n2 = Counter(), Counter()
    for t in texts_b:
        c1 = Counter(); t1 = normalize_n1(t, vocab, c1); agg_n1.update(c1); n1_counts.append(sum(c1.values()))
        c2 = Counter(); t2 = normalize_n2(t, c2); agg_n2.update(c2); n2_counts.append(sum(c2.values()))
        out["n1"].append(t1); out["n2"].append(t2); out["n3"].append(normalize_n1(t2, vocab))
    changed = {}
    for variant, arr in out.items():
        changed[variant] = {lab: int(sum(1 for a, b, l in zip(texts_b, arr, labels) if a != b and l == lab)) for lab in ("left", "right")}
    repl_per_label = {lab: int(sum(n for n, l in zip(n1_counts, labels) if l == lab)) for lab in ("left", "right")}
    del_per_label = {lab: int(sum(n for n, l in zip(n2_counts, labels) if l == lab)) for lab in ("left", "right")}
    report = {
        "unit_tests_passed": n_tests, "vocab_size": len(vocab),
        "texts_changed_vs_v3b": changed, "n1_replacements_per_label": repl_per_label, "n2_deletions_per_label": del_per_label,
        "top30_n1_mappings": [{"original": k, "replacement": normalize_n1(k, vocab), "count": v} for k, v in agg_n1.most_common(30)],
        "n2_phrase_deletions": int(agg_n2.get("__address_phrase__", 0)), "n2_token_deletions": int(agg_n2.get("__address_token__", 0)),
    }
    (OUT / "normalize_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    pl.DataFrame({"ID": df.get_column("ID"), "text_n1": out["n1"], "text_n2": out["n2"], "text_n3": out["n3"], "n1_repl": n1_counts, "n2_del": n2_counts}).write_parquet(OUT / "normalized_texts.parquet")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("wrote normalized_texts.parquet + normalize_report.json")


if __name__ == "__main__":
    main()
