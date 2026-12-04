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

from lexicon import build_lexicon, candidates

START = "<s>"
END = "</s>"


class WordHMM:
    name = "Metod 1 (HMM)"

    def __init__(self, l1=0.9, l2=0.09, l3=0.01):
        self.l1, self.l2, self.l3 = l1, l2, l3

    def fit(self, sentences):
        """Räknar unigram och bigram (med START och END runt varje mening) och bygger lexikonet."""
        self.lexicon = build_lexicon(sentences)
        # TODO

    def log_prob(self, prev, word):
        """log P(word | prev) med linjär interpolation. Blir aldrig -inf tack vare eps-termen."""
        # TODO
        raise NotImplementedError

    def restore(self, tokens):
        """Tar en mening utan prickar och returnerar den mest sannolika meningen med prickar."""
        # TODO (tills vidare returneras indata oförändrad)
        return list(tokens)


if __name__ == "__main__":
    # Snabbtest på den lilla testfilen:  python word_hmm.py
    from common import read_sentences
    hmm = WordHMM()
    hmm.fit(read_sentences("data/toy.txt"))
    for s in ["jag har en hund", "kom hit har", "det ar for sent"]:
        print(s, "->", " ".join(hmm.restore(s.split())))
