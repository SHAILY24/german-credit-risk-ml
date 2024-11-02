# Credit Risk Assessment (CRAM)

A machine learning project that predicts credit default risk on the
**Statlog (German Credit Data)** dataset, compares three classifiers, and
explains their predictions using SHAP. A small Flask app renders the results
and explainability plots as a static report.

## Overview

The project trains and evaluates:

- **Random Forest** (with `GridSearchCV` hyperparameter tuning)
- **Gradient Boosting**
- **Neural Network** (Keras / TensorFlow, feed-forward)

Class imbalance in the training data is addressed with SMOTE. Model behaviour
is interpreted with SHAP summary plots for the tree models
(`TreeExplainer`) and the neural network (`DeepExplainer`).

## Dataset

[Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)
from the UCI Machine Learning Repository.

- 1,000 instances, 20 attributes (7 numerical, 13 categorical)
- Binary target: good vs. bad credit (700 / 300)

Data files (`german.data`, `german.data-numeric`, `german.doc`) are included
under `data/` for convenience.

## Project Structure

```
app.py                  Flask app serving the results report
generate_results.py     Trains models, computes metrics, writes saved_results.pkl + SHAP plots
src/
  data_preprocessing.py Loading, encoding, train/test split
  models.py             Random Forest, Gradient Boosting, Neural Network
  evaluation.py         Classification metrics helpers
  explainable_ai.py     SHAP plots for tree and deep models
  main.py               CLI pipeline (alternative to the Flask flow)
templates/index.html    Report template
static/styles.css       Report styling
data/                   German Credit Data files
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

1. Generate model results and SHAP plots:

   ```bash
   python generate_results.py
   ```

   This writes `saved_results.pkl` and SHAP PNGs into `static/output/`.

2. Configure environment variables (copy and edit):

   ```bash
   cp .env.example .env
   ```

   | Variable   | Purpose                          |
   | ---------- | -------------------------------- |
   | `PORT`     | Port the Flask app binds to      |
   | `AUTHOR`   | Name shown in the report header  |
   | `EMAIL`    | Contact email shown in the report |
   | `LINKEDIN` | LinkedIn URL shown in the report |

3. Run the web report:

   ```bash
   python app.py
   ```

## Notes

- Metrics depend on the run (hyperparameter search, NN training, SMOTE
  sampling); no fixed performance numbers are claimed here. Run
  `generate_results.py` to produce current figures.
- This is a personal/educational project on a public benchmark dataset.

## Dependencies

See `requirements.txt`. Core libraries: scikit-learn, TensorFlow/Keras,
SHAP, imbalanced-learn, pandas, NumPy, Flask.

## License

MIT — see [LICENSE](LICENSE).
