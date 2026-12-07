"""
Evaluering av alla tre systemen med samma kod och samma data.

Mått (antal rätt och antal tokens rapporteras alltid tillsammans):
- Tvetydiga ord: tokens med minst två kandidater i lexikonet. Huvudmåttet, eftersom det är
  här systemen skiljer sig åt.
- Okända ord: tokens som saknas i träningslexikonet.
- Berörda ord: tokens som innehåller a eller o.
- Totalt: alla tokens. Ligger nära 100 % redan för baslinjen, eftersom de flesta ord bara
  har en möjlig form, och säger därför lite om skillnaden mellan systemen.
- Per ord: de 10 vanligaste tvetydiga orden var för sig.

Utvecklingsdatan används för att ställa in parametrar. Testdatan används en enda gång,
när alla system är färdiga.

Kör:
    python evaluate.py --train data/train.txt --eval data/dev.txt
    python evaluate.py --train data/train.txt --eval data/test.txt
"""

import argparse

from collections import Counter # import Counter
from baseline import Baseline
from common import read_sentences, strip
from lexicon import build_lexicon, candidates, is_ambiguous
from logreg import LogRegRestorer
from word_hmm import WordHMM


def evaluate(system, gold_sentences, lexicon):
    """
    Tar bort prickarna ur varje facitmening, kör system.restore och jämför med facit.
    Returnerar en dict med (antal rätt, antal tokens) per mått, samma par per ord för de
    10 vanligaste tvetydiga orden, och en lista över fel (ord, gissning, facit, mening).
    """
    top_forms = top_ambiguous_forms(lexicon)

    correct = Counter() # antal rätt per mått
    total = Counter()   # antal tokens per mått
    form_correct = Counter()
    form_total = Counter()
    errors = []

    for gold in gold_sentences:
        stripped = [strip(w) for w in gold]
        guess = system.restore(stripped)
        # utdata ska ha samma längd som indata
        assert len(guess) == len(gold), f"{system.name}: fel längd på utdata"

        for obs, g, ans in zip(stripped, guess, gold):
            ok = g == ans

            categories = ["totalt"]
            if obs not in lexicon:
                categories.append("okända")
            elif is_ambiguous(lexicon, obs):
                categories.append("tvetydiga")
            else:
                categories.append("otvetydiga")
            if "a" in obs or "o" in obs:
                categories.append("berörda")

            for c in categories:
                total[c] += 1
                correct[c] += ok

            if obs in top_forms:
                form_total[obs] += 1
                form_correct[obs] += ok

            if not ok:
                errors.append((obs,g, ans, " ".join(gold)))

    return {
        "mått": {c: (correct[c], total[c]) for c in MEASURES},
        "per_form": {f: (form_correct[f], form_total[f]) for f in top_forms},
        "fel": errors,
    }

# Måtten i den ordning de skrivs ut. "otvetydiga" räknas bara för kontrollen att
# tvetydiga + otvetydiga + okända = totalt, och visas inte i tabellen.
MEASURES = ["tvetydiga", "okända", "berörda", "totalt", "otvetydiga"]
SHOWN = ["tvetydiga", "okända", "berörda", "totalt"]

def top_ambiguous_forms(lexicon, n=10):
    """De n tvetydiga ord där baslinjen gör flest fel i träningsdatan. Samma urval som
    metod 2, så att tabellen visar de ord där systemen faktiskt skiljer sig åt."""
    ambiguous = [form for form in lexicon if is_ambiguous(lexicon, form)]
    ambiguous.sort(key=lambda form: sum(lexicon[form].values()) - max(lexicon[form].values()),
                   reverse=True)
    return ambiguous[:n]

def fmt(pair):
    """(rätt, totalt) -> '87.3 % (1234)'. Antalet tokens står alltid med."""
    right, n = pair
    return f"{100 * right / n:5.1f} % ({n})" if n else "   -  (0)"

def print_results(results_by_system):
    """Skriver ut huvudtabellen och tabellen per ord, med procent och antal."""
    names = list(results_by_system)
    width = 27

    print("\nHuvudtabell: träffsäkerhet (antal tokens)")
    print(f"{'Mått':<12}" + "".join(f"{n:>{width}}" for n in names))
    for m in SHOWN:
        cells = [fmt(results_by_system[n]["mått"][m]) for n in names]
        print(f"{m:<12}" + "".join(f"{c:>{width}}" for c in cells))

    forms = list(results_by_system[names[0]]["per_form"])
    print("\nPer form: träffsäkerhet (antal tokens)")
    print(f"{'Form':<12}" + "".join(f"{n:>{width}}" for n in names))
    for f in forms:
        cells = [fmt(results_by_system[n]["per_form"][f]) for n in names]
        print(f"{f:<12}" + "".join(f"{c:>{width}}" for c in cells))

def sanity_checks(gold_sentences, lexicon):
    """
    Tre kontroller av att evalueringen själv räknar rätt (spår 2:s 'klart när'):
    1. Ett system som returnerar facit får 100 % på alla mått.
    2. Ett system som returnerar indata får exakt andelen ord som saknar prickar.
    3. Tvetydiga + otvetydiga + okända = totalt.
    """
    class Oracle:
        """Låtsassystem som returnerar facit, mening för mening i samma ordning som evaluate
        går igenom dem. Uppslag på meningen utan prickar fungerar inte, eftersom olika
        meningar kan bli identiska när prickarna tas bort."""
        name = "facit"
        def __init__(self):
            self.remaining = iter(gold_sentences)
        def restore(self, tokens):
            return list(next(self.remaining))

    class Identity:
        name = "indata"
        def restore(self, tokens):
            return list(tokens)

    r = evaluate(Oracle(), gold_sentences, lexicon)["mått"]
    assert all(right == n for right, n in r.values()), "facit får inte 100 %"

    r = evaluate(Identity(), gold_sentences, lexicon)["mått"]
    words = [w for s in gold_sentences for w in s]
    no_dots = sum(w == strip(w) for w in words)
    assert r["totalt"] == (no_dots, len(words)), "indata ger fel andel"

    n = r["totalt"][1]
    assert r["tvetydiga"][1] + r["otvetydiga"][1] + r["okända"][1] == n, "summan stämmer inte"
    print("Kontrollerna gick igenom.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--eval", required=True)
    args = parser.parse_args()

    train = read_sentences(args.train)
    gold = read_sentences(args.eval)
    lexicon = build_lexicon(train)
    sanity_checks(gold, lexicon)


    results = {}
    for system in [Baseline(), WordHMM(), LogRegRestorer()]:
        system.fit(train)
        results[system.name] = evaluate(system, gold, lexicon)
    print_results(results)


if __name__ == "__main__":
    main()
