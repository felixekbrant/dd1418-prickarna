"""
Förbehandling: hämtar svensk text och skapar tränings-, utvecklings- och testdata.

Korpus: svenska Wikipedia från Hugging Face,
    load_dataset("wikimedia/wikipedia", "20231101.sv")
med en artikel per rad (fältet "text").

Urval och filter:
- Artiklar dras slumpmässigt med fast seed tills vi har cirka TARGET_WORDS ord.
  Artiklarna ligger sorterade i datamängden, så de första N vore inget representativt urval.
- Artiklar kortare än MIN_WORDS ord kastas. Svenska Wikipedia innehåller många botgenererade
  mallartiklar som upprepar samma meningar och annars skulle snedvrida resultaten.
- Allt från rubrikerna Se även, Referenser, Källor, Noter och Externa länkar klipps bort (mest listor).

Uppdelning: per artikel i 80 % träning, 10 % utveckling och 10 % test. Uppdelningen görs
per artikel och inte per mening, så att text från samma artikel aldrig hamnar i både
träning och test.

Facit skapas automatiskt: originaltexten innehåller prickarna, och systemen får se
samma text med prickarna borttagna (common.strip).

Kör:  python preprocess.py --outdir data
"""

import argparse
import random

from datasets import load_dataset

from common import write_sentences

SEED = 1418                  # gör urval och uppdelning reproducerbara
TARGET_WORDS = 1_000_000     # ungefärlig textmängd att samla, räknat i ord
MIN_WORDS = 300              # kortare artiklar kastas (ofta botgenererade)

# Rubriker som inleder artikelns slutdel med länklistor; allt från dem klipps bort
END_HEADINGS = {"se även", "referenser", "källor", "noter", "externa länkar"}


def read_documents():
    """
    Hämtar Wikipedia, drar slumpmässiga artiklar enligt urvalet och filtren ovan
    och returnerar en lista av strängar, en per artikel.
    """
    
    articles = load_dataset("wikimedia/wikipedia", "20231101.sv", split="train").shuffle(seed=SEED)

    selected_documents = []     # artiklar som klarat filtren
    total_words = 0             # antal ord hittills

    for article in articles:
        text = article["text"]

        # Klipp bort slutdelen (länklistor), som börjar vid t.ex. "Se även" eller "Referenser"
        kept_lines = []
        for line in text.split("\n"):
            # Städa raden före jämförelsen: rubriker kan ha blanksteg och stor bokstav
            if line.strip().lower() in END_HEADINGS:
                break
            kept_lines.append(line)

        text = "\n".join(kept_lines)   # sätt ihop raderna igen

        # Räkna orden efter klippningen, så att länklistor inte räknas in
        word_count = len(text.split())

        # Hoppa över korta artiklar (ofta botgenererade mallartiklar)
        if word_count < MIN_WORDS:
            continue

        selected_documents.append(text)
        total_words += word_count

        # Sluta när vi har samlat tillräckligt med text
        if total_words >= TARGET_WORDS:
            break

    return selected_documents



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
