"""
Baslinje: väljer alltid den vanligaste kandidaten för varje ord, oberoende av sammanhanget.

Baslinjen visar hur långt man kommer utan kontext. Skillnaden mellan baslinjen och de två
metoderna är alltså det som kontexten bidrar med. Okända ord lämnas oförändrade.
"""

from lexicon import build_lexicon, candidates


class Baseline:
    name = "Baslinje"

    def fit(self, sentences):
        self.lexicon = build_lexicon(sentences)

    def restore(self, tokens):
        """Tar en mening utan prickar och returnerar den med återställda prickar."""

        restored = []
        for token in tokens:
            cands = candidates(self.lexicon, token)
            restored.append(cands[0] if cands else token)
        return restored
