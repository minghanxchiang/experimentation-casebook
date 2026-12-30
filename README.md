# Experimentation casebook

A/B tests where the naive comparison gives the wrong answer, and how to get the right one.
Each case is adapted from an experiment I analysed in industry. The data is **simulated** from
a stated data generating process with a known true effect, so every method can be checked
against the truth. No real data, product names or results are used.

| # | Case | The trap | What fixes it |
|---|---|---|---|
| 1 | [Did the new recommender win, or just fill empty slots?](01-read-more-recommendations/) | The hit-rate metric favours the legacy rule; filtering on list length conditions on a post-treatment variable | A strict exposure-and-attribution metric; stratifying on a pre-treatment article property |
| 2 | Price test: does a higher price hurt retention? *(in progress)* | Retention is only observed for payers, and price changes who pays | ITT on revenue per exposed user; Lee bounds for payer retention |

Each case folder has `simulate.py` (the DGP), `analysis.py` (a [marimo](https://marimo.io)
notebook that also runs as a script), the figures and a write-up.

```bash
pip install -r requirements.txt
cd 01-read-more-recommendations && python simulate.py data && python analysis.py
```
