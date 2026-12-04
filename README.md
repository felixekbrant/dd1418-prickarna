# De försvunna prickarna – DD1418

Återställer å, ä och ö i svensk text där de har ersatts med a och o. Tre system jämförs:
en baslinje (vanligaste formen), en HMM med Viterbi på ordbigram och logistisk regression.

## Installation

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Svenska Wikipedia från Hugging Face: `wikimedia/wikipedia`, delmängd `20231101.sv`.
Urval, filter och seed: se `preprocess.py`. Datan laddas inte upp eftersom den går att hämta.

```
python preprocess.py --outdir data
```

## Körning

```
python evaluate.py --train data/train.txt --eval data/dev.txt    # under arbetet
python evaluate.py --train data/train.txt --eval data/test.txt   # en gång, när alla system är färdiga
python demo.py
```

## Filer

| Fil | Innehåll |
| --- | --- |
| `common.py` | Dataformat, gemensamt gränssnitt för systemen och hjälpfunktioner (`strip`, läsa och skriva data) |
| `preprocess.py` | Korpus till `data/train.txt`, `dev.txt`, `test.txt` |
| `lexicon.py` | Kandidatlexikon och statistik |
| `baseline.py` | Baslinje |
| `word_hmm.py` | Metod 1: HMM med Viterbi |
| `logreg.py` | Metod 2: logistisk regression (scikit-learn) |
| `evaluate.py` | Evaluering av alla system |
| `demo.py` | Interaktiv demo |
| `data/toy.txt` | Liten testfil för utveckling |
