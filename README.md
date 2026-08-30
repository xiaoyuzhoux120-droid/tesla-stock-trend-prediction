# Tesla Stock Trend Prediction — ML Approach

A machine-learning study that predicts the **daily upward/downward movement**
of Tesla (TSLA) stock using historical OHLCV data. The project compares four
classic supervised-learning models and discusses why price/volume features
alone are insufficient for a highly volatile stock such as Tesla.

> Educational / research project. **Not** investment advice.

## Overview

The goal is a binary classification task: will tomorrow's close be higher than
tomorrow's open? Using Tesla's daily historical data (2010–2022), the pipeline:

1. Loads OHLCV data (`data/TSLA.csv`).
2. Labels each day: `1` if next-day `Close > Open`, else `0`.
3. Engineers **7-day lagged features** for Open / High / Low / Close / Volume.
4. Splits chronologically (80% train, 20% test) to respect time ordering.
5. Trains and evaluates four models.

## Models

| Model | Notes |
|-------|-------|
| Logistic Regression | Baseline linear classifier |
| Decision Tree | Interpretable single tree |
| Random Forest | Ensemble; also tuned via `RandomizedSearchCV` |
| SVM (SVC) | RBF kernel, `probability=True` for ROC |

## Results (summary)

All models perform close to random on this task — the best accuracy is roughly
**0.53** (Random Forest). This reflects the weak linear correlation between the
selected features and the next-day trend, and underscores Tesla's inherent
volatility. The conclusion of the accompanying paper is that future work should
incorporate external signals (news, policy, macro indicators) and advanced
deep-learning frameworks rather than relying on price/volume alone.

## Repository structure

```
tesla-stock-trend-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   └── predict_tesla.py          # clean, runnable pipeline
├── data/
│   └── TSLA.csv                  # Tesla historical OHLCV (2010–2022)
├── docs/
│   ├── PACSPR-104005 G8 终稿.docx   # final research paper (English)
│   └── Final_Project_of_Jimmy(1)(1)(2)(2).docx  # draft paper
├── presentation/
│   └── Final Project of Jimmy (Ulti).pptx        # defense slides (15 pages)
├── notebook/
│   └── finalproject (Ulti).html    # original Jupyter export (provenance)
└── figures/                       # generated plots (after running)
```

## Getting started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the pipeline

```bash
python src/predict_tesla.py
```

Optional arguments:

```bash
python src/predict_tesla.py --data-path path/to/TSLA.csv
python src/predict_tesla.py --no-figures
```

The script prints data info, classification reports and an AUC summary, and
saves all figures (distributions, price trends, correlation matrix, confusion
matrices, ROC curves) into `figures/`. It uses the non-interactive `Agg`
backend, so it runs fine on headless machines / CI.

## Requirements

- Python 3.8+
- pandas, numpy, matplotlib, scikit-learn, seaborn

## Authors

Zhenyu Wang (Jimmy) — Xiamen No.1 High School of Fujian, Xiamen, China.

## License

Provided for educational and research purposes. See the paper in `docs/` for
full citations and methodology details.
