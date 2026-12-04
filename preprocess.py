"""
Förbehandling: hämtar svensk text och skapar tränings-, utvecklings- och testdata.

Korpus: svenska Wikipedia från Hugging Face,
    load_dataset("wikimedia/wikipedia", "20231101.sv")
med en artikel per rad (fältet "text").

Urval och filter:
- Artiklar dras slumpmässigt med fast seed tills vi har cirka TARGET_TOKENS tokens.
  Artiklarna ligger sorterade i datamängden, så de första N vore inget representativt urval.
- Artiklar kortare än MIN_WORDS ord kastas. Svenska Wikipedia innehåller många botgenererade
  mallartiklar som upprepar samma meningar och annars skulle snedvrida resultaten.
- Allt från rubrikerna Referenser, Källor och Externa länkar klipps bort (mest listor).

Uppdelning: per artikel i 80 % träning, 10 % utveckling och 10 % test. Uppdelningen görs
per artikel och inte per mening, så att text från samma artikel aldrig hamnar i både
träning och test.

Facit skapas automatiskt: originaltexten innehåller prickarna, och systemen får se
samma text med prickarna borttagna (common.strip).

Kör:  python preprocess.py --outdir data
"""

import argparse
import random

from common import write_sentences

SEED = 1418
TARGET_TOKENS = 5_000_000
MIN_WORDS = 300


def read_documents():
    """
    Hämtar Wikipedia, drar slumpmässiga artiklar enligt urvalet och filtren ovan
    och returnerar en lista av strängar, en per artikel.
    """
    # TODO
    raise NotImplementedError


def tokenize(document):
    """
    Delar en artikel i meningar och tokens, list[list[str]], allt i gemener.
    Skiljetecken blir egna tokens. Meningsgräns vid . ! ?
    """
    # TODO
    raise NotImplementedError


def split_documents(documents):
    """Delar artiklarna i 80/10/10 med random.Random(SEED). Returnerar (train, dev, test)."""
    # TODO
    raise NotImplementedError


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="data")
    args = parser.parse_args()

    docs = read_documents()
    train, dev, test = split_documents(docs)
    for name, part in [("train", train), ("dev", dev), ("test", test)]:
        sentences = [s for d in part for s in tokenize(d)]
        write_sentences(sentences, f"{args.outdir}/{name}.txt")
        print(f"{name}: {len(part)} artiklar, {len(sentences)} meningar")


if __name__ == "__main__":
    main()
