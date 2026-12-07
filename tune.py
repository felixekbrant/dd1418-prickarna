"""
Ställer in parametrarna på utvecklingsdatan: C för metod 2 och lambda för metod 1.
Varje system tränas och utvärderas för sig, så att bara det som ändras körs om.

Kör:  python tune.py | tee results/tuning_dev.txt
"""

from common import read_sentences
from evaluate import evaluate
from lexicon import build_lexicon
from logreg import LogRegRestorer
from word_hmm import WordHMM

train = read_sentences("data/train.txt")
dev = read_sentences("data/dev.txt")
lexicon = build_lexicon(train)


def accuracy(results, measure="tvetydiga"):
    """Träffsäkerhet i procent för ett mått."""
    right, total = results["mått"][measure]
    return 100 * right / total


# Metod 2: prova några värden på C
for C in [0.1, 1.0, 10.0, 100.0]:
    system = LogRegRestorer(C=C)
    system.fit(train)
    print(f"Metod 2, C={C}: tvetydiga {accuracy(evaluate(system, dev, lexicon)):.2f} %")

# Metod 1: prova några kombinationer av lambda (l1 bigram, l2 unigram, l3 eps; summa 1)
for l1, l2, l3 in [(0.9, 0.09, 0.01), (0.7, 0.29, 0.01), (0.99, 0.009, 0.001)]:
    system = WordHMM(l1=l1, l2=l2, l3=l3)
    system.fit(train)
    print(f"Metod 1, lambda=({l1}, {l2}, {l3}): tvetydiga {accuracy(evaluate(system, dev, lexicon)):.2f} %")