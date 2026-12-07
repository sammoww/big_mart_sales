# Big Mart Sales Prediction

An end-to-end regression exercise on the Big Mart sales dataset: exploratory analysis, data cleaning, feature engineering, and predicting `Item_Outlet_Sales` for each product and store.

## What's inside

**`main.ipynb`: sales prediction**
- **EDA:** distributions of the target and of the categorical features (item type, fat content, outlet size, location and type), plus cross-tabulations between them.
- **Cleaning:** fills missing `Item_Weight` with the mean and `Outlet_Size` with the mode, and merges inconsistent labels (`LF`, `low fat` → `Low Fat`; `reg` → `Regular`).
- **Feature engineering:** groups items into Food, Drinks and Non-Consumable from their ID prefix, and derives `Outlet_Years` from the establishment year.
- **Encoding:** label encoding and one-hot encoding.
- **Models:** Linear Regression and an AdaBoost Regressor, evaluated with RMSE and R².

**`naive_bayes_classification.ipynb`**
- A small spam vs. not-spam text classifier using `CountVectorizer` and Multinomial Naive Bayes.

## Tech stack

Python · pandas · NumPy · scikit-learn · Matplotlib · Jupyter

## Running it

```bash
pip install -r requirements.txt jupyter
jupyter notebook main.ipynb
```
