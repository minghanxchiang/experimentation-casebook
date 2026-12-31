# Experimentation casebook

A/B tests where the naive comparison gives the wrong answer, and how to get the right one.
Each case is adapted from an experiment I analysed in industry. The data is **simulated** from
a stated data generating process with a known true effect, so every method can be checked
against the truth. No real data, product names or results are used.

| # | Case | The trap | What fixes it |
|---|---|---|---|
| 0 | [How I design an experiment](00-experiment-design/) | Sizing a non-binary or per-user ratio metric with a proportions calculator; extrapolating users linearly | One design doc for both tests: hypotheses → metrics → assignment → tracking → baseline → sample size → duration, with one pooled-variance check |
| 1 | [Did the new recommender win, or just fill empty slots?](01-read-more-recommendations/) | The hit-rate metric favours the legacy rule; filtering on list length conditions on a post-treatment variable | A strict exposure-and-attribution metric; stratifying on a pre-treatment article property |
| 2 | [Does a higher price hurt retention?](02-price-test/) | Retention exists only for payers, and price changes who pays; IV fixes non-compliance, not selection | Keep every viewer in the sample: subscribers and revenue per viewer (ITT); argue the direction of the bias in the payer comparison |

Each case folder has `simulate.py` (the DGP), `analysis.py` (a [marimo](https://marimo.io)
notebook that also runs as a script), the figures and a write-up.

```bash
pip install -r requirements.txt
cd 01-read-more-recommendations && python simulate.py data && python analysis.py
```
