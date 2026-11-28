# Terminal Growth Rate & DCF Lab (Streamlit)

**Prof. V. Ravichandran · The Mountain Path Academy** · https://themountainpathacademy.com

An interactive teaching app on the single most influential assumption in a DCF: the terminal growth rate.

## What it does
| Tab | What students learn |
|---|---|
| 1 · Terminal value | Value-driver formula, reinvestment = g ÷ ROIC, no-growth value vs value of growth, five guardrails |
| 2 · DCF & TV share | Explicit forecast where growth and ROIC fade to the stable state, EV → equity waterfall, TV share vs forecast length |
| 3 · Sensitivity | g × WACC and g × ROIC heatmaps (value per share, EV or TV share) |
| 4 · Monte Carlo | Correlated simulation of g, WACC and ROIC: value distribution, P5–P95, probability TV share > 80% |
| 5 · Reverse DCF | Market-implied terminal g (full fade model with a root solver, or single-stage) vs the currency ceiling |
| 6 · Banks & NBFCs | Equity model with ROE, Ke, payout, justified P/E and P/B |
| 7 · Country anchors | Editable inflation, real growth and 10-year yields; ceilings update everywhere |
| 8 · Learn | The three rules, exercises and links to the Q&A guide, web lab and Colab notebook |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Companion resources
- Q&A guide: https://themountainpathacademy.com/terminal-growth-rate-estimation
- Web lab: https://themountainpathacademy.com/terminal-growth-rate-lab
- Notebook: https://themountainpathacademy.com/terminal-growth-rate-lab.ipynb

Inputs are illustrative teaching values — update bond yields before real use. Not investment advice.

[LinkedIn](https://www.linkedin.com/in/trichyravis) · [GitHub](https://github.com/trichyravis)
