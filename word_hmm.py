"""
Metod 1: dold Markovmodell (HMM) på ordnivå, avkodad med Viterbi.

Återanvändning från labbarna:
- Lab 2 (BigramTrainer/BigramTester)
- Lab 3 (ViterbiBigramDecoder): Här är tillstånden ord, så tillståndsrymden består i varje
  position bara av ordets kandidater
"""

import math
from collections import defaultdict

from lexicon import build_lexicon, candidates

START = "<s>"
END = "</s>"
EPS = 1e-6   # konstanten i interpolationen; termen blir l3 * EPS, så att log aldrig blir -inf


class WordHMM:
    name = "Metod 1 (HMM)"

    def __init__(self, l1=0.9, l2=0.09, l3=0.01):
        self.l1, self.l2, self.l3 = l1, l2, l3

    def fit(self, sentences):
        """Räknar unigram och bigram (med START och END runt varje mening) och bygger lexikonet."""
        self.lexicon = build_lexicon(sentences)
        self.unigram_count = defaultdict(int)
        self.bigram_count = defaultdict(lambda: defaultdict(int))
        self.total_words = 0

        for sentence in sentences:
            words = [START] + sentence + [END]
            for prev, word in zip(words, words[1:]):
                self.unigram_count[prev] += 1
                self.bigram_count[prev][word] += 1
            self.unigram_count[END] += 1
            self.total_words += len(words)

        self.bigram_count = {w: dict(c) for w, c in self.bigram_count.items()}
        self.unigram_count = dict(self.unigram_count)

    def log_prob(self, prev, word):
        """log P(word | prev) med linjär interpolation. Blir aldrig -inf tack vare eps-termen."""
        prev_count = self.unigram_count.get(prev, 0)
        bigram = self.bigram_count.get(prev, {}).get(word, 0)
        p_bigram = bigram / prev_count if prev_count else 0.0
        p_unigram = self.unigram_count.get(word, 0) / self.total_words
        return math.log(self.l1 * p_bigram + self.l2 * p_unigram + self.l3 * EPS)

    def restore(self, tokens):
        """Tar en mening utan prickar och returnerar den mest sannolika meningen med prickar."""
        if not tokens:
            return []

        # Tillståndsrymden i varje position: ordets kandidater.
        states = [candidates(self.lexicon, t) or [t] for t in tokens]

        v = [dict() for _ in tokens]
        backptr = [dict() for _ in tokens]

        for k in states[0]:
            v[0][k] = self.log_prob(START, k)
            backptr[0][k] = START

        # Induktionssteg
        for t in range(1, len(tokens)):
            for k in states[t]:
                best_score, best_i = -math.inf, None
                for i in states[t - 1]:
                    score = v[t - 1][i] + self.log_prob(i, k)
                    if score > best_score:
                        best_score, best_i = score, i
                v[t][k] = best_score
                backptr[t][k] = best_i

        last = max(states[-1], key=lambda k: v[-1][k] + self.log_prob(k, END))

        # Bakåtspårning
        words = [last]
        for t in range(len(tokens) - 1, 0, -1):
            words.append(backptr[t][words[-1]])
        return words[::-1]


if __name__ == "__main__":
    from common import read_sentences
    hmm = WordHMM()
    hmm.fit(read_sentences("data/toy.txt"))
    for s in ["jag har en hund", "kom hit har", "det ar for sent"]:
        print(s, "->", " ".join(hmm.restore(s.split())))
