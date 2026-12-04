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
    """Bygger lexikonet från meningar med prickar. Returnerar dict[str, Counter]."""
    # TODO
    raise NotImplementedError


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
    # TODO
    raise NotImplementedError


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
