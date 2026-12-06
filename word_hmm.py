"""
Metod 1: dold Markovmodell (HMM) på ordnivå, avkodad med Viterbi.

Modell
------
De dolda tillstånden är de rätta orden (med prickar) och observationerna är orden utan prickar.
Emissionen är deterministisk: P(observation | ord) = 1 om ordet blir observationen när
prickarna tas bort, annars 0. Därför återstår bara övergångssannolikheterna, och Viterbi
söker den följd av kandidater w_1 ... w_n som maximerar

    sum_i log P(w_i | w_{i-1}),   där varje w_i väljs bland kandidaterna för ord i.

Övergångssannolikheterna är ordbigram med linjär interpolation:

    P(w_i | w_{i-1}) = l1 * P^(w_i | w_{i-1}) + l2 * P^(w_i) + l3 * eps

Varje mening omges av start- och slutsymboler. Okända ord lämnas oförändrade.
l1, l2 och l3 ställs in på utvecklingsdatan.

Återanvändning från labbarna
----------------------------
- Lab 2 (BigramTrainer/BigramTester): räkningen av unigram och bigram och den linjära
  interpolationen.
- Lab 3 (ViterbiBigramDecoder): Viterbialgoritmens struktur med initiering, induktionssteg,
  bakåtpekare och bakåtspårning. Lab 3 arbetade på teckennivå med en fast tillståndsrymd på
  30 tecken och täta matriser. Här är tillstånden ord, så tillståndsrymden består i varje
  position bara av ordets kandidater, och matriserna ersätts av listor och dictar.
"""

import math
from collections import defaultdict

from lexicon import build_lexicon, candidates

START = "<s>"
END = "</s>"
EPS = 1e-6   # sannolikhet för en helt osedd övergång, så att log aldrig blir -inf


class WordHMM:
    name = "Metod 1 (HMM)"

    def __init__(self, l1=0.9, l2=0.09, l3=0.01):
        self.l1, self.l2, self.l3 = l1, l2, l3

    def fit(self, sentences):
        """Räknar unigram och bigram (med START och END runt varje mening) och bygger lexikonet."""
        self.lexicon = build_lexicon(sentences)
        # Samma datastrukturer som i Lab 2:s BigramTrainer.
        self.unigram_count = defaultdict(int)
        self.bigram_count = defaultdict(lambda: defaultdict(int))
        self.total_words = 0

        for sentence in sentences:
            words = [START] + sentence + [END]
            # Lab 2:s process_token: räkna ordet och paret (föregående ord, ordet).
            for prev, word in zip(words, words[1:]):
                self.unigram_count[prev] += 1
                self.bigram_count[prev][word] += 1
            self.unigram_count[END] += 1
            self.total_words += len(words)

        # defaultdict kan inte pickle:as med lambda, och uppslag ska inte skapa poster.
        self.bigram_count = {w: dict(c) for w, c in self.bigram_count.items()}
        self.unigram_count = dict(self.unigram_count)

    def log_prob(self, prev, word):
        """log P(word | prev) med linjär interpolation. Blir aldrig -inf tack vare eps-termen."""
        # Samma formel som entropiberäkningen i Lab 2:s BigramTester.
        prev_count = self.unigram_count.get(prev, 0)
        bigram = self.bigram_count.get(prev, {}).get(word, 0)
        p_bigram = bigram / prev_count if prev_count else 0.0
        p_unigram = self.unigram_count.get(word, 0) / self.total_words
        return math.log(self.l1 * p_bigram + self.l2 * p_unigram + self.l3 * EPS)

    def restore(self, tokens):
        """Tar en mening utan prickar och returnerar den mest sannolika meningen med prickar."""
        if not tokens:
            return []

        # Tillståndsrymden i varje position: ordets kandidater. Ett okänt ord har bara
        # en kandidat, sig självt, och lämnas därmed oförändrat.
        states = [candidates(self.lexicon, t) or [t] for t in tokens]

        # Lab 3: v[t][k] = bästa log-sannolikhet för en väg som slutar i tillstånd k
        # i position t, och backptr[t][k] = föregående tillstånd på den vägen.
        # Täta numpy-matriser byts mot en dict per position, med bara kandidaterna.
        v = [dict() for _ in tokens]
        backptr = [dict() for _ in tokens]

        # Initiering (Lab 3): övergång från START till varje kandidat i första positionen.
        # Emissionen är 1 (log 0) för alla kandidater och behöver inte läggas till.
        for k in states[0]:
            v[0][k] = self.log_prob(START, k)
            backptr[0][k] = START

        # Induktionssteg (Lab 3): för varje position t och tillstånd k, välj det
        # föregående tillståndet i som ger högst v[t-1][i] + log P(k | i).
        for t in range(1, len(tokens)):
            for k in states[t]:
                best_score, best_i = -math.inf, None
                for i in states[t - 1]:
                    score = v[t - 1][i] + self.log_prob(i, k)
                    if score > best_score:
                        best_score, best_i = score, i
                v[t][k] = best_score
                backptr[t][k] = best_i

        # Avslutning: övergången till END avgör vilket sista ord som är bäst.
        # (I Lab 3 lades END in som ett extra tecken sist i strängen i stället.)
        last = max(states[-1], key=lambda k: v[-1][k] + self.log_prob(k, END))

        # Bakåtspårning (Lab 3): följ bakåtpekarna från slutet till början och vänd listan.
        words = [last]
        for t in range(len(tokens) - 1, 0, -1):
            words.append(backptr[t][words[-1]])
        return words[::-1]


if __name__ == "__main__":
    # Snabbtest på den lilla testfilen:  python word_hmm.py
    from common import read_sentences
    hmm = WordHMM()
    hmm.fit(read_sentences("data/toy.txt"))
    for s in ["jag har en hund", "kom hit har", "det ar for sent"]:
        print(s, "->", " ".join(hmm.restore(s.split())))
