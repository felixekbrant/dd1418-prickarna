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
Urval, filter och seed (1418) finns i
`preprocess.py`, så uppdelningen i tränings-, utvecklings- och testdata blir densamma vid
varje körning. 

```
python preprocess.py --outdir data
```

## Körning

```
python tune.py                                                   # ställer in λ och C på utvecklingsdatan
python evaluate.py --train data/train.txt --eval data/dev.txt    # utvärdering på utvecklingsdatan
python evaluate.py --train data/train.txt --eval data/test.txt   # testdatan, kördes en gång
python train_models.py                                           # tränar och sparar modellerna till demon
python demo.py                                                   # interaktiv demo
```

## Resultat

`results/tuning_dev.txt` innehåller parameterinställningen och `results/test.txt` testkörningen
som rapporten bygger på.

## Filer

| Fil | Innehåll |
| --- | --- |
| `common.py` | Dataformat, gemensamt gränssnitt för systemen och hjälpfunktioner |
| `preprocess.py` | Korpus till `data/train.txt`, `dev.txt`, `test.txt` |
| `lexicon.py` | Kandidatlexikon och statistik |
| `baseline.py` | Baslinje |
| `word_hmm.py` | Metod 1: HMM med Viterbi |
| `logreg.py` | Metod 2: logistisk regression  |
| `tune.py` | Inställning av λ och C på utvecklingsdatan |
| `evaluate.py` | Utvärdering av alla system, med kontroller av utvärderingskoden |
| `train_models.py` | Tränar och sparar modellerna som demon använder |
| `demo.py` | Interaktiv demo |
| `data/toy.txt` | Liten testfil för utveckling |