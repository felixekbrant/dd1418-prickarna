"""
Metod 2: logistisk regression för de tvetydiga ord där baslinjen gör flest fel.

För vart och ett av de N_FORMS tvetydiga ord där baslinjen gör flest fel (t.ex. ar, for, har)
tränas en egen klassificerare som väljer bland ordets kandidater utifrån orden runt omkring.
Till skillnad från HMM:en i metod 1, som bara ser föregående ord, ser klassificeraren
kontext åt båda hållen. Alla andra ord får baslinjens svar.

Urval av ord: ett ord rangordnas efter hur många fel baslinjen gör på det i träningsdatan,
alltså alla förekomster minus den vanligaste formens. Att i stället välja de vanligaste
tvetydiga orden fungerar sämre, eftersom ord som att/ätt och om/öm är vanliga men nästan
aldrig fel, så där har kontext inget att tillföra.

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

N_FORMS = 10                  # antal tvetydiga ord som får en egen klassificerare
POSITIONS = (-2, -1, 1, 2)    # grannordens positioner relativt det tvetydiga ordet
PAD = "<pad>"                 # ersätter grannord som ligger utanför meningen


class LogRegRestorer:
    name = "Metod 2 (log. regression)"

    def __init__(self, C=10.0):
        self.C = C            # regularisering; 10 valt på utvecklingsdatan (se results/tuning_dev.txt)

    def fit(self, sentences):
        """
        Tränar metod 2 på meningar med prickar, i tre steg:
        a. Väljer de N_FORMS tvetydiga ord där baslinjen gör flest fel i träningsdatan.
        b. Samlar för varje sådant ord features och rätt svar för alla förekomster.
        c. Tränar en DictVectorizer och en LogisticRegression per ord.
        """
        # Baslinjen behövs både för lexikonet och för att svara på alla övriga ord
        self.baseline = Baseline()
        self.baseline.fit(sentences)

        # a. Välj de N_FORMS tvetydiga ord där baslinjen gör flest fel, dvs. där kontext
        #    har mest att tillföra. Fel = alla förekomster minus den vanligaste formens.
        baseline_errors = Counter()
        for stripped_word, form_counts in self.baseline.lexicon.items():
            if len(form_counts) >= 2:
                total = sum(form_counts.values()) # summan av alla räkningar för ordet
                most_common_count = max(form_counts.values()) # räkningen för den vanligaste formen
                baseline_errors[stripped_word] = total - most_common_count

        self.target_forms = []
        for form, count in baseline_errors.most_common(N_FORMS):
            self.target_forms.append(form)

        # b. Samla features och rätt svar för varje förekomst av de valda orden
        training_features = {form: [] for form in self.target_forms}   # feature-dicts per ord
        training_answers = {form: [] for form in self.target_forms}    # rätt form per ord

        for sentence in sentences:
            stripped_sentence = [strip(word) for word in sentence]   # hela meningen utan prickar
            for i, stripped_word in enumerate(stripped_sentence):
                if stripped_word in training_features:
                    training_features[stripped_word].append(self.features(stripped_sentence, i))
                    training_answers[stripped_word].append(sentence[i])

        # c. Träna en DictVectorizer och en LogisticRegression per ord
        self.models = {}   # ord -> (vectorizer, modell)
        for form in self.target_forms:
            vectorizer = DictVectorizer()
            X = vectorizer.fit_transform(training_features[form])   # feature-dicts -> gles matris
            model = LogisticRegression(C=self.C, max_iter=1000)
            model.fit(X, training_answers[form])   # lär sig vikter från features och rätt svar
            self.models[form] = (vectorizer, model)

    def features(self, stripped_tokens, i):
        """
        Bygger features för ordet på plats i: grannorden på positionerna -2, -1, +1 och +2.
        stripped_tokens är meningen utan prickar.
        """
        context_features = {}   # grannord och deras position relativt ordet, t.ex. {"-1=ar": 1}

        for offset in POSITIONS:
            position = i + offset   # grannordets plats i meningen

            # Grannordet, eller PAD om positionen ligger utanför meningen
            if 0 <= position < len(stripped_tokens):
                word = stripped_tokens[position]
            else:
                word = PAD
            context_features[f"{offset:+d}={word}"] = 1

        return context_features

    def restore(self, tokens):
        """Tar en mening utan prickar och returnerar den med återställda prickar."""
        # Baslinjens svar för alla ord; skrivs över nedan för de ord som har en egen modell
        restored = self.baseline.restore(tokens)

        for i, token in enumerate(tokens):
            if token in self.models:
                vectorizer, model = self.models[token]   # hämta paret för ordet
                X = vectorizer.transform([self.features(tokens, i)])   # features för position i -> matris
                restored[i] = str(model.predict(X)[0])   # modellens val ersätter baslinjens

        return restored