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
    # TODO
    raise NotImplementedError


def print_results(results_by_system):
    """Skriver ut huvudtabellen och tabellen per ord, med procent och antal."""
    # TODO
    raise NotImplementedError


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--eval", required=True)
    args = parser.parse_args()

    train = read_sentences(args.train)
    gold = read_sentences(args.eval)
    lexicon = build_lexicon(train)

    results = {}
    for system in [Baseline(), WordHMM(), LogRegRestorer()]:
        system.fit(train)
        results[system.name] = evaluate(system, gold, lexicon)
    print_results(results)


if __name__ == "__main__":
    main()
