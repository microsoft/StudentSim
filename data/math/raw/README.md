# Put the FoundationalASSIST extract here

The mathematics domain is built from FoundationalASSIST, which ASSISTments distributes behind a Responsible Use Agreement. That agreement licenses the corpus to the user rather than making it redistributable, so this directory starts empty and you fill it from your own copy.

## What to obtain

Accept the agreement on the dataset page, then download the three CSVs into this directory:

```text
data/math/raw/Interactions.csv
data/math/raw/Problems.csv
data/math/raw/Skills.csv
```

## Then build

Some answer keys in the release are wrong, through arithmetic slips and through problems whose figure was lost when the text was extracted, leaving a question that cannot be answered from what remains. A model solved each problem on its own and the problems whose keys it disputed are left out, so that no student is scored against an answer that is not the right one. `data/math/audit_excluded.sha256` lists them by fingerprint, and the build finds them in your extract:

```bash
python -m studentsim.data.math.build --raw data/math/raw --out data/math
```

To check the keys again yourself, run `python -m studentsim.data.math.audit` and pass its output with `--exclude`. `--no-audit` builds with every key taken as correct; the resulting corpus differs from the one the released configs assume.

The next step calls a language model, so configure credentials for your provider first. It writes the guidance the tutor gives:

```bash
python -m studentsim.data.math.generate
```

This step exists because the source corpus is licensed to the user rather than redistributable, so nothing that carries their content can be shipped here. When it finishes, the generated records follow the StudentSimEval protocol for the same problem, the same student answer, and the same correct answer, but with tutor guidance written by the model. The wording therefore differs from run to run.
