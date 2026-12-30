# Big Mart Sales Prediction

An exploratory retail machine-learning notebook that uses product and outlet features to estimate `Item_Outlet_Sales` with XGBoost regression. This is a learning and portfolio demonstration, not a production forecast or validated sales-planning tool.

[Open the notebook in Colab](https://colab.research.google.com/github/visheshjain392/Big-Mart-Sales-Prediction/blob/main/Big_Mart_Sales_Prediction.ipynb)

## Data and setup

The notebook expects one CSV at `/content/big_mart_data.csv`, containing product identifiers, weight, fat content, visibility, item type, MRP, outlet identifier, establishment year, size, location type, outlet type and `Item_Outlet_Sales`.

The repository does not include the CSV. Obtain a dataset you are authorized to use. The notebook uses NumPy, pandas, Matplotlib, seaborn, scikit-learn and XGBoost. Upload the CSV and run cells in order in a compatible Colab environment; dependency versions are not pinned.

## Workflow

1. Inspect and visualize the data.
2. Fill missing item weight with the mean and missing outlet size using the mode by outlet type; normalize fat-content labels.
3. Encode categorical features, separate the sales target and randomly split records 80/20 (`random_state=2`).
4. Fit `XGBRegressor()` and report training and holdout R² scores (multiplied by 100 in the notebook). RMSE is not currently calculated.

## Evaluation limitations and next steps

The current preprocessing is fitted before the split, so holdout feature information influences training preprocessing. Fit preprocessing only on training data, handle unseen categories, add RMSE/MAE alongside R² and compare against a simple baseline. A random record split does not verify future-date or unseen-outlet performance. Use a split appropriate to the intended prediction task and document dataset provenance, dependency versions and reproducible metrics before relying on the model.

No production performance, sales improvement or independently reproduced model metric is established by this notebook.

See [scikit-learn's guidance on data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) for the evaluation principle.
