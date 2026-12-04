"""
Metod 2: logistisk regression för de vanligaste tvetydiga orden.

För vart och ett av de N_FORMS vanligaste tvetydiga orden (t.ex. har, for, ar) tränas en
egen klassificerare som väljer bland ordets kandidater utifrån orden runt omkring.
Till skillnad från HMM:en i metod 1, som bara ser föregående ord, ser klassificeraren
kontext åt båda hållen. Alla andra ord får baslinjens svar.

Features: orden på positionerna -2, -1, +1 och +2 som en dict per förekomst, t.ex.
    {"-1=jag": 1, "+1=en": 1, "+2=hund": 1, "-2=<pad>": 1}
omvandlad till en gles vektor med DictVectorizer. Kontextorden tas utan prickar, eftersom
indata saknar prickar även när systemet används. Annars skulle facit läcka in i träningen.

Implementation: LogisticRegression och DictVectorizer från scikit-learn. Klassificeraren
hanterar två eller tre kandidater direkt. Regulariseringen (parametern C) ställs in på
utvecklingsdatan.
"""

from collections import Counter

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from baseline import Baseline
from common import strip

N_FORMS = 10
POSITIONS = (-2, -1, 1, 2)
PAD = "<pad>"


class LogRegRestorer:
    name = "Metod 2 (log. regression)"

    def __init__(self, C=1.0):
        self.C = C

    def fit(self, sentences):
        """
        1. Väljer de N_FORMS vanligaste tvetydiga orden (räknat i antal förekomster).
        2. Samlar för varje sådant ord features och rätt svar för alla förekomster.
        3. Tränar en DictVectorizer och en LogisticRegression per ord.
        """
        self.baseline = Baseline()
        self.baseline.fit(sentences)
        # TODO

    def features(self, stripped_tokens, i):
        """Feature-dict för position i i en mening utan prickar."""
        # TODO
        raise NotImplementedError

    def restore(self, tokens):
        """Tar en mening utan prickar och returnerar den med återställda prickar."""
        # TODO (tills vidare används baslinjens svar)
        return self.baseline.restore(tokens)
