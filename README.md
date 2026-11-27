# Ice Cream Sales vs Temperature — Regression

Predicting daily **Ice Cream Sales** from **Temperature (Celsius)**, comparing **Linear
Regression** vs **Polynomial Regression** using a scikit-learn `Pipeline`.

## Dataset

`Ice Cream Sales and Temperature.csv` — 45 rows, originally 4 columns, reduced to 2 after
preprocessing:

| Column | Type | Description |
|---|---|---|
| `Temperature (Celsius)` | int | Recorded temperature |
| `Ice Cream Sales` | int | Units sold (target) |

`Date` and `Time` were dropped: `Date` was constant across all 45 rows (zero predictive
value), and `Time` was a redundant proxy for `Temperature` (temperature rose steadily
with time of day) as well as being a non-numeric string the model couldn't use directly.

No missing values, no duplicates in the remaining columns.

## How to Run

1. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib scikit-learn jupyter
   ```
2. Place `Ice Cream Sales and Temperature.csv` in the same folder as the notebook.
3. Open and run all cells:
   ```bash
   jupyter notebook icecream.ipynb
   ```
4. The last cell prompts for a temperature and prints the predicted sales.

## Pipeline Steps Explained

1. **Import libraries** — `pandas`/`numpy` for data handling, `matplotlib` for plotting,
   `scikit-learn` modules for splitting, pipelines, scaling, regression, and metrics.

2. **Load & explore, drop irrelevant columns** — load the CSV, then
   `df.drop(["Date", "Time"], axis=1, inplace=True)` removes the two columns that carry
   no useful signal (see Dataset section above). `.info()` confirms the two remaining
   columns are both numeric with no nulls; `isna().sum()` and `duplicated().sum()`
   confirm data cleanliness.

3. **Features, target, train/test split** — `X = df.drop("Ice Cream Sales", axis=1)`
   (just `Temperature (Celsius)`), `y = df["Ice Cream Sales"]`.
   `train_test_split(test_size=0.2, random_state=42)` reserves 20% of rows for
   evaluation on unseen data.

4. **Preprocessing pipeline (`num_pipeline`)** — `SimpleImputer(strategy="median")`
   guards against any future missing values; `StandardScaler()` scales `Temperature` to
   mean 0, std 1, which matters once squared temperature terms are introduced.

5. **Model A — Linear Regression pipeline** — `num_pipeline` feeds into
   `LinearRegression()`. Trained with `.fit(X_train, y_train)`, evaluated on `X_test`
   with R²/RMSE.

6. **Model B — Polynomial Regression pipeline (degree=2)** — adds
   `PolynomialFeatures(degree=2, include_bias=False)`, generating `Temperature²` in
   addition to `Temperature`. This lets the model capture a curved relationship — e.g.,
   sales might accelerate faster at higher temperatures rather than rising at a constant
   rate.

7. **Compare models** — both evaluated on the same `X_test`/`y_test` using R² and RMSE.

8. **Final predictive function** — `best_pipeline = linear_pipeline if r2_linear >=
   r2_poly else poly_pipeline` selects the stronger model. `predict_sales(temperature)`
   builds a one-row DataFrame with the exact training column name
   `"Temperature (Celsius)"` (spacing and parentheses must match exactly) and returns
   `best_pipeline.predict(...)[0]`.

9. **New user input** — collects a `temperature` value via `input()`, converts to
   `float`, and calls `predict_sales()` to print the predicted sales figure.

## Results

| Model | R² | RMSE |
|---|---|---|
| Linear Regression | 0.8820 | 4.1157 |
| Polynomial Regression (deg=2) | **0.9273** | **3.2314** |

**Winner: Polynomial Regression** — noticeably higher R² and lower RMSE, suggesting the
Temperature-vs-Sales relationship curves rather than following a perfectly straight line
(consistent with the intuition that ice cream demand can rise disproportionately once
temperatures get high enough).

## Example Prediction

```
Enter temperature (Celsius): 25
Predicted Ice Cream Sales at 25.0°C: 28.47
```
