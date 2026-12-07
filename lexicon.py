"""
Kandidatlexikon: för varje ord utan prickar, vilka ord med prickar det kan vara och hur ofta.

    lexicon["har"] == Counter({"har": n1, "här": n2, "hår": n3})

Lexikonet byggs enbart från träningsdatan. Alla tre systemen väljer bland kandidaterna i
lexikonet; de kan aldrig föreslå ett ord som inte finns där.

- Tvetydigt ord: minst två kandidater (t.ex. har -> har/här/hår, for -> for/för).
- Okänt ord: saknas i lexikonet. Det lämnas oförändrat av alla system.

Kör:  python lexicon.py --train data/train.txt --test data/test.txt
"""

import argparse
from collections import Counter, defaultdict

from common import read_sentences, save, strip


def build_lexicon(sentences):
    """
    Bygger kandidatlexikonet från träningsdatan.

    Indata:  en lista av meningar med prickar, t.ex. [["jag", "har", "en", "hund"], ...]
    Utdata:  en dict där nyckeln är ett ord utan prickar och värdet en Counter som räknar
             hur ofta varje form med prickar förekommit, t.ex.
             {"har": Counter({"har": 41230, "här": 9870, "hår": 112}), ...}
    """
    # En dict vars värden är Counters
    lexicon = defaultdict(Counter)

    for sentence in sentences:
        for word in sentence:
            # Ta bort prickarna för att få nyckeln
            key = strip(word)
            # Räkna en förekomst av originalformen under den nyckeln
            lexicon[key][word] += 1

    # Gör om till vanlig dict så att uppslag på okända ord inte skapar tomma poster
    return dict(lexicon)


def candidates(lexicon, stripped_token):
    """Kandidaterna för ett ord utan prickar, vanligaste först. Tom lista om ordet är okänt."""
    if stripped_token not in lexicon:
        return []
    return [w for w, _ in lexicon[stripped_token].most_common()]


def is_ambiguous(lexicon, stripped_token):
    return len(candidates(lexicon, stripped_token)) >= 2


def statistics(lexicon, sentences):
    """
    Skriver ut statistik för en datamängd: antal tokens och typer, andel tokens som
    innehåller a eller o, andel tvetydiga tokens och andel okända tokens.
    """
    tokens = [word for sentence in sentences for word in sentence]
    stripped_tokens = [strip(word) for word in tokens]
    n_tokens = len(tokens)

    # Berörda: ord som kan ha förlorat prickar, dvs. innehåller a eller o utan prickar
    n_affected = sum(1 for s in stripped_tokens if "a" in s or "o" in s)
    n_ambiguous = sum(1 for s in stripped_tokens if is_ambiguous(lexicon, s))
    n_unknown = sum(1 for s in stripped_tokens if s not in lexicon)

    print(f"Meningar: {len(sentences)}")
    print(f"Tokens: {n_tokens}, typer: {len(set(tokens))}")
    print(f"Berörda (a/o):  {n_affected / n_tokens:.1%}")
    print(f"Tvetydiga:      {n_ambiguous / n_tokens:.1%}")
    print(f"Okända:         {n_unknown / n_tokens:.1%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--test")
    parser.add_argument("--out", default="models/lexicon.pkl")
    args = parser.parse_args()

    train = read_sentences(args.train)
    lexicon = build_lexicon(train)
    save(lexicon, args.out)
    statistics(lexicon, train)
    if args.test:
        statistics(lexicon, read_sentences(args.test))


if __name__ == "__main__":
    main()
