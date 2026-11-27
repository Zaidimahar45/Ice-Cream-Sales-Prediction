# Ice Cream Sales Prediction Using Machine Learning

A beginner Machine Learning project that predicts ice cream sales from temperature using Linear Regression.

## Project Steps
1. Data preprocessing
2. Exploratory Data Analysis (EDA) with graphs
3. Linear Regression model
4. Model evaluation

## Dataset
- File name: `Ice Cream Sales and Temperature.csv`
- Size: 45 rows and 4 original columns
- Columns: Date, Time, Temperature (Celsius), Ice Cream Sales
- Source: [HammadHasan2004/ice-cream-sales-temperature-regression](https://github.com/HammadHasan2004/ice-cream-sales-temperature-regression)

## Tools
Python, Google Colab, pandas, NumPy, Matplotlib, Seaborn, scikit-learn

## Results (9 test rows)
| Metric | Value |
| --- | --- |
| MAE | 3.70 |
| MSE | 16.94 |
| RMSE | 4.12 |
| R2 Score | 0.88 |

## Limitations
- Sales mostly rise up to 27°C and then fall, so a straight line cannot capture the turning point.
- The dataset is small.
- The data may be artificial (not confirmed).

## Project Files
- `Ice_Cream_Sales_Prediction.ipynb`: project code and outputs
- `Report_GitHub.pdf`: project report

## How to Run
1. Open the notebook in Google Colab.
2. Get the dataset and upload it to the `/content` folder with the file name shown above.
3. Run the cells in order from top to bottom.
