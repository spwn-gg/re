# Bundled models

`general.json` is the general model used by `respwn-eval onboard` for repos with fewer than 50
risky labels: a logistic history model plus the stacked LLM verdict, pooled over the Django and
QEMU benchmarks. It holds only numbers (see `respwn/modelfile.py`); no benchmark code is in it.

To rebuild it (needs local Django and QEMU benchmark data and cached LLM verdicts):

```sh
respwn-eval train-general --out data/general.pkl
respwn-eval export-json data/general.pkl src/respwn/models/general.json
```
