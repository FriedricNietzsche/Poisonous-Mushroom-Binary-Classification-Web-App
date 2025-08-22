# Poisonous Mushroom Binary Classification Web App

An interactive Streamlit app to classify mushrooms as edible or poisonous. It ships with multiple models, rich evaluation (metrics, curves, confusion matrix), threshold tuning, and feature importance to help you understand and compare model behavior.

## What’s inside
- Multiple classifiers: SVM, Logistic Regression, Random Forest, k-NN, Naive Bayes, and optional LightGBM (if installed)
- Sidebar controls for data encoding, split ratio, random seed, and class weights
- Adjustable decision threshold with optional auto-optimization (F1 or cost-sensitive)
- Metrics (Accuracy, Precision, Recall, F1, ROC AUC) and plots (ROC, PR, Confusion Matrix)
- Tabs UI: Metrics, Curves, Confusion Matrix, Feature Importance, Predictions, Threshold Analysis
- Optional feature exclusion (odor, spore-print-color) and label noise to validate robustness
- Stratified train/test split for reliable evaluation


## Images
https://github.com/user-attachments/assets/1d2876dc-7380-41b7-8142-993b354dcd0f
![](images/demo.mp4)
![](images/image.png)
![](images/image-1.png)
![](images/image-2.png)
![](images/image-3.png)
## Quick start
```powershell
# from the project folder
python -m venv .venv
\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

If you want to enable the LightGBM option:
```powershell
pip install lightgbm
```

## Dataset
Place `mushrooms.csv` in the project root. The app detects the target column (`type`) and encodes categorical features. You can choose between:
- Label encoding: each category becomes an integer (fast/simple; can be limiting for linear models)
- One-hot encoding: categories expanded to binary columns (safer for linear models)

## How to use
1. Start the app (see Quick start) and open the browser link.
2. In the sidebar:
	 - Data & Split:
		 - Encoding: One-hot or Label
		 - Test size and Random seed
		 - Optional: Exclude “odor” and/or “spore-print-color” to avoid leakage and get more realistic metrics (after testing realized this casued my models to be too accurate)
		 - Optional: Label noise (%) — flips a fraction of training labels to verify robustness
	 - Choose Classifier: pick a model and adjust its hyperparameters
	 - Evaluation:
		 - Decision threshold (0.0–1.0)
		 - Normalize Confusion Matrix
		 - Optional: Optimize threshold (F1 or cost-sensitive objective)
		 - Optional: Use class weights (balanced)
	 - Validation:
		 - Use cross-validation, number of folds, and a quick GridSearch option (small safe grids)
3. Click “Classify” to train/evaluate.
4. Explore the tabs:
	 - Metrics: accuracy, precision, recall, F1, ROC AUC
	 - Curves: ROC and Precision-Recall with AUC
	 - Confusion Matrix: normalized or counts
	 - Feature Importance: native importances or absolute coefficients (and optional permutation importance)
	 - Predictions: shows example rows with true label, score, predicted label, and threshold
	 - Threshold Analysis: precision/recall/F1 vs threshold curves

## Technical ML Notes
- Target encoding: `type` is converted to binary with poisonous=1, edible=0. This makes thresholding and cost-sensitive evaluation straightforward.
- Categorical features: one-hot encoding avoids ordinality assumptions for linear models; label encoding is compact but can distort distances/linear relations. Tree-based models (RF, LightGBM) are robust to label encoding but still benefit from one-hot on rare categories.
- Metrics:
	- ROC AUC evaluates ranking quality across thresholds; PR AUC is more informative under class imbalance.
	- Reported Precision/Recall/F1 depend on the current decision threshold (default 0.5 unless optimized).
- Thresholding: optimizing F1 can overemphasize balance; cost-sensitive thresholding lets you penalize false negatives more heavily (useful when missing a poisonous mushroom is costly).
- Cross-validation: k-fold CV reduces variance in estimates. We use stratified folds and F1 by default; you can switch to ROC AUC or custom scorers with minimal code changes.
- Class weights: `balanced` adjusts loss to counter skewed classes and often improves Recall on the minority class.
- Leakage considerations: features like “odor” can perfectly reveal the label. This is valid if such features are available at prediction time, but it can mask issues. Use the exclusion toggles to test robustness and avoid overclaiming generalization.
- Feature importance:
	- Tree importances reflect split gain frequency and can be biased toward high-cardinality features; coefficients in LR assume standardized, independent inputs.
	- Permutation importance is model-agnostic and measures impact on a validation set, but it’s slower and sensitive to correlated features.
- Validation caveats: Use the same preprocessing in CV folds (the app encodes upfront on the full dataset—sufficient here due to categorical-only inputs and leak-insensitive encoders, but for production pipelines use ColumnTransformer + Pipeline inside CV to avoid subtle leakage).
- Limitations: No scaling of numeric inputs (dataset is categorical); no monotonic constraints; minimal hyperparameter search by default; SHAP/partial dependence could be added for deeper interpretability.


## Why do I get 100% metrics sometimes?
The mushroom dataset contains highly predictive features (notably “odor”; often “spore-print-color”). These can nearly perfectly separate classes, so you may see all metrics near 1.0. This doesn’t mean the models are broken; it reflects the dataset’s signal.

To validate models realistically:
- Toggle “Exclude ‘odor’ feature” (and optionally “spore-print-color”) and re-run
- Add a little label noise and confirm metrics/curves respond accordingly
- Try different seeds or increase test size

## Tips
- SVM uses `probability=True` to enable probability-based metrics and curves
- One-hot encoding is usually best for linear models (Logistic Regression)
- Use class weights when classes are imbalanced (balanced option)
- Try the quick GridSearch for stronger baselines; then expand grids if needed

## Troubleshooting
- “ModuleNotFoundError: lightgbm”: install LightGBM or leave it disabled; other models work without it
- If Streamlit shows warnings when running `python app.py`, use `streamlit run app.py` instead
- If metrics are all 1.0 and plots look perfect, disable “odor” and try again

## License
For personal/educational use. Replace with your preferred license if needed.

