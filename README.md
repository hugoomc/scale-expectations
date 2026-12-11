# Scale Expectations

**Can a trained athlete gain muscle without gaining fat? One month of my own data.**

Personal ("pet") project for the Data Mining course at Universitat Pompeu Fabra, by Hugo Martínez (2026).

During November 2026, the first month of a diet set by a nutritionist, I tracked my body weight,
tape measurements, strength in the gym and two bioimpedance tests. The goal was to check whether,
after ~4 years of training, I can still gain muscle while losing fat (body recomposition).

## Main findings

- Weight was almost flat: linear trend of **+0.08 kg/week** (+0.33 kg in four weeks).
- Strength improved clearly: estimated 1RM **+5.6 %** (incline dumbbell press) and **+5.7 %** (lat pulldown).
- Arm, chest and shoulder measurements increased slightly (+0.3 to +1.0 cm).
- Body fat did **not** go down (7.0 % → 7.2 %), and the bioimpedance changes (+0.95 kg fat + muscle)
  do not match the scale (+0.2 kg), so they are within the noise of the method.
- A regression with trend + weekday explains the weight log exactly (R² = 1). The weigh-ins were
  rounded/tidied by hand when written down, so the weight series is treated as approximate.

Conclusion: a slow lean gain rather than a true recomposition; one month is too short to answer the question.

## Repository structure

```
data/
  weighins.csv            12 morning weigh-ins (date, weight_kg), rounded by hand
  tape_measurements.csv   arm, chest, shoulders (cm) at start and end of the month
  gym_lifts.csv           first working set of two exercises at start and end
  body_composition.csv    two bioimpedance tests by my nutritionist
src/
  analysis.py             full analysis: cleaning, features, trends, figures
figures/                  figures used in the report (PDF + PNG)
results/                  text summary and derived tables produced by the script
report/
  report.tex              report source (ACM sigconf template)
  report.pdf              final 3-page report
```

## How to reproduce

Requires Python 3.10+.

```bash
pip install -r requirements.txt
python src/analysis.py
```

This regenerates everything in `figures/` and `results/` (see `results/summary.txt` for all
numbers quoted in the report). To rebuild the PDF, compile `report/report.tex` with `pdflatex`
(the `acmart` class is included in TeX Live and Overleaf).

## Methods in short

- **Derived features:** estimated one-rep max with the Epley formula `load × (1 + reps/30)`;
  fat mass = weight × body-fat %; relative change of each indicator.
- **Time series:** centred 3-reading moving average (≈ one week) and least-squares linear trend.
- **Seasonality:** residuals by weekday and a regression with weekday as an extra variable.
- **Outliers:** z-scores with threshold |z| > 2.
- **Consistency check:** change in fat mass + muscle mass compared with the change on the scale.

## Data and privacy

All data is about me and was collected by me. No other person can be identified from it.
The weight log was rounded by hand when it was written down (see the report).
