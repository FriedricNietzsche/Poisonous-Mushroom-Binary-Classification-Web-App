import streamlit as st 
import pandas as pd 
import numpy as np 
from sklearn.svm import SVC 
from sklearn.linear_model import LogisticRegression 
from sklearn.ensemble import RandomForestClassifier 
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder 
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score 
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, auc
from sklearn.metrics import precision_score, recall_score, accuracy_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.inspection import permutation_importance
try:
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

def main():
    st.title("Binary Classification Web App - Poisonous Mushrooms")
    st.sidebar.title("Binary Classification Web app")
    st.markdown("Are your mushrooms edible or poisonous? 🍄")
    st.sidebar.markdown("Are your mushrooms edible or poisonous? 🍄")
    # Data & split controls
    st.sidebar.subheader("Data & Split")
    encoding = st.sidebar.selectbox("Encoding", ["One-hot", "Label"], help="Choose how to encode categorical features.")
    exclude_odor = st.sidebar.checkbox("Exclude 'odor' feature", value=False)
    exclude_spore = st.sidebar.checkbox("Exclude 'spore-print-color' feature", value=False)
    test_size = st.sidebar.slider("Test size", 0.1, 0.5, 0.3, 0.05)
    seed = st.sidebar.number_input("Random seed", min_value=0, value=0, step=1)

    df = load_raw()
    if st.sidebar.checkbox("Show raw data", False):
        st.subheader("Mushroom Data Set (Classification)")
        st.write(df)

    X, y, feature_names, class_names = prepare_data(df, encoding, drop_cols=[c for c in ["odor", "spore-print-color"] if ((c == "odor" and exclude_odor) or (c == "spore-print-color" and exclude_spore))])
    X_train, X_test, y_train, y_test = split(X, y, test_size=test_size, seed=seed)

    # Optional label noise to verify robustness
    noise_pct = st.sidebar.slider("Label noise (%)", 0, 30, 0, 1)
    if noise_pct > 0:
        rng = np.random.default_rng(seed)
        n_flip = int(len(y_train) * (noise_pct / 100.0))
        if n_flip > 0:
            idx = rng.choice(len(y_train), size=n_flip, replace=False)
            # Flip binary labels 0<->1
            y_train_np = y_train.to_numpy() if hasattr(y_train, 'to_numpy') else np.asarray(y_train)
            y_train_np[idx] = 1 - y_train_np[idx]
            try:
                y_train.iloc[idx] = y_train_np[idx]
            except Exception:
                # If y_train is ndarray
                y_train = pd.Series(y_train_np, index=y_train.index if hasattr(y_train, 'index') else None)

    # Classifier selection
    st.sidebar.subheader("Choose Classifier")
    classifier_options = [
        "Support Vector Machine (SVM)",
        "Logistic Regression",
        "Random Forest",
        "k-Nearest Neighbors",
        "Naive Bayes",
    ]
    if LIGHTGBM_AVAILABLE:
        classifier_options.append("LightGBM")
    classifier = st.sidebar.selectbox("Classifier", classifier_options)
    apply_class_weights = st.sidebar.checkbox("Use class weights (balanced)", value=False, help="Mitigate class imbalance in supported models.")

    # Evaluation controls
    threshold = st.sidebar.slider("Decision threshold", 0.0, 1.0, 0.5, 0.01, key="threshold")
    normalize_cm = st.sidebar.checkbox("Normalize confusion matrix", value=True, key="normalize_cm")
    metrics = st.sidebar.multiselect("What metrics to plot?", ("Confusion Matrix","ROC Curve","Precision-Recall Curve"), default=["Confusion Matrix","ROC Curve","Precision-Recall Curve"])    
    optimize_threshold = st.sidebar.checkbox("Optimize threshold", value=False, help="Find a threshold that maximizes F1 or a cost function.")
    objective = st.sidebar.selectbox("Optimization objective", ["F1", "Cost (FN weighted)"], index=0)
    fn_weight = st.sidebar.number_input("False Negative weight", min_value=1.0, value=5.0, step=0.5, help="Penalty for false negatives when using cost objective.")

    # Validation controls
    st.sidebar.subheader("Validation")
    enable_cv = st.sidebar.checkbox("Use cross-validation", value=False)
    cv_folds = st.sidebar.slider("CV folds", 3, 10, 5)
    quick_grid = st.sidebar.checkbox("Run quick grid search", value=False, help="Small GridSearchCV for selected model.")

    # Classifier-specific UI and run
    if classifier == "Support Vector Machine (SVM)":
        st.sidebar.subheader("Model Hyperparameters")
        C = st.sidebar.number_input("C (Regularization parameter)", 0.01,10.0,step=0.01,key='C')
        kernel = st.sidebar.radio("Kernel", ("rbf","linear"),key="kernel", help="'rbf' is non-linear; 'linear' exposes coefficients.")
        gamma = st.sidebar.radio("Gamma (Kernel Coefficient)",("scale","auto"),key = "gamma")
        if st.sidebar.button("Classify",key="classify_svm"):
            st.subheader("Support Vector Machine (SVM) Results")
            model = SVC(C=C, kernel=kernel, gamma=gamma, probability=True, class_weight=('balanced' if apply_class_weights else None))
            model = maybe_grid_search(model, classifier, quick_grid, cv_folds, X_train, y_train)
            if enable_cv:
                cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
                scores = cross_val_score(model, X, y, cv=cv, scoring='f1', n_jobs=-1)
                st.info(f"CV F1: {scores.mean():.3f} ± {scores.std():.3f}")
            model.fit(X_train,y_train)
            y_scores = get_probabilities(model, X_test)
            if optimize_threshold:
                threshold = find_best_threshold(y_test, y_scores, objective=objective, fn_weight=fn_weight)
            y_pred = (y_scores >= threshold).astype(int)
            show_results(y_test, y_scores, y_pred, metrics, model, X_test, class_names, threshold, normalize_cm, feature_names)

    elif classifier == "Logistic Regression":
        st.sidebar.subheader("Model Hyperparameters")
        C = st.sidebar.number_input("C (Regularization parameter)", 0.01,10.0,step=0.01,key='C_LR')
        max_iter = st.sidebar.slider("Maximum iterations",100,500,key="max_iter")
        if st.sidebar.button("Classify",key="classify_lr"):
            st.subheader("Logistic Regression Results")
            model = LogisticRegression(C=C, max_iter=max_iter, class_weight=('balanced' if apply_class_weights else None))
            model = maybe_grid_search(model, classifier, quick_grid, cv_folds, X_train, y_train)
            if enable_cv:
                cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
                scores = cross_val_score(model, X, y, cv=cv, scoring='f1', n_jobs=-1)
                st.info(f"CV F1: {scores.mean():.3f} ± {scores.std():.3f}")
            model.fit(X_train,y_train)
            y_scores = get_probabilities(model, X_test)
            if optimize_threshold:
                threshold = find_best_threshold(y_test, y_scores, objective=objective, fn_weight=fn_weight)
            y_pred = (y_scores >= threshold).astype(int)
            show_results(y_test, y_scores, y_pred, metrics, model, X_test, class_names, threshold, normalize_cm, feature_names)

    elif classifier == "Random Forest":
        st.sidebar.subheader("Model Hyperparameters")
        n_estimators = st.sidebar.number_input("Number of trees in the forest", 100,5000,step=10,key="n_estimators")
        max_depth = st.sidebar.number_input("Maximum depth of the tree",1,50,step=1,key="max_depth")
        bootstrap = st.sidebar.radio("Bootstrap Samples when building trees",("True","False"),key="bootstrap")
        if st.sidebar.button("Classify",key="classify_rf"):
            st.subheader("Random Forest Results")
            bootstrap_bool = True if bootstrap == "True" else False
            model = RandomForestClassifier(n_estimators=n_estimators,max_depth=max_depth,bootstrap=bootstrap_bool,n_jobs=-1, class_weight=('balanced' if apply_class_weights else None), random_state=seed)
            model = maybe_grid_search(model, classifier, quick_grid, cv_folds, X_train, y_train)
            if enable_cv:
                cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
                scores = cross_val_score(model, X, y, cv=cv, scoring='f1', n_jobs=-1)
                st.info(f"CV F1: {scores.mean():.3f} ± {scores.std():.3f}")
            model.fit(X_train,y_train)
            y_scores = get_probabilities(model, X_test)
            if optimize_threshold:
                threshold = find_best_threshold(y_test, y_scores, objective=objective, fn_weight=fn_weight)
            y_pred = (y_scores >= threshold).astype(int)
            show_results(y_test, y_scores, y_pred, metrics, model, X_test, class_names, threshold, normalize_cm, feature_names)

    elif classifier == "k-Nearest Neighbors":
        st.sidebar.subheader("Model Hyperparameters")
        n_neighbors = st.sidebar.slider("n_neighbors", 1, 50, 5)
        weights = st.sidebar.selectbox("weights", ["uniform", "distance"], index=0)
        if st.sidebar.button("Classify", key="classify_knn"):
            st.subheader("k-NN Results")
            model = KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights)
            model = maybe_grid_search(model, classifier, quick_grid, cv_folds, X_train, y_train)
            if enable_cv:
                cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
                scores = cross_val_score(model, X, y, cv=cv, scoring='f1', n_jobs=-1)
                st.info(f"CV F1: {scores.mean():.3f} ± {scores.std():.3f}")
            model.fit(X_train, y_train)
            y_scores = get_probabilities(model, X_test)
            if optimize_threshold:
                threshold = find_best_threshold(y_test, y_scores, objective=objective, fn_weight=fn_weight)
            y_pred = (y_scores >= threshold).astype(int)
            show_results(y_test, y_scores, y_pred, metrics, model, X_test, class_names, threshold, normalize_cm, feature_names)

    elif classifier == "Naive Bayes":
        st.sidebar.subheader("Model Hyperparameters")
        if st.sidebar.button("Classify", key="classify_nb"):
            st.subheader("Naive Bayes Results")
            model = GaussianNB()
            if enable_cv:
                cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
                scores = cross_val_score(model, X, y, cv=cv, scoring='f1', n_jobs=-1)
                st.info(f"CV F1: {scores.mean():.3f} ± {scores.std():.3f}")
            model.fit(X_train, y_train)
            y_scores = get_probabilities(model, X_test)
            if optimize_threshold:
                threshold = find_best_threshold(y_test, y_scores, objective=objective, fn_weight=fn_weight)
            y_pred = (y_scores >= threshold).astype(int)
            show_results(y_test, y_scores, y_pred, metrics, model, X_test, class_names, threshold, normalize_cm, feature_names)

    elif classifier == "LightGBM" and LIGHTGBM_AVAILABLE:
        st.sidebar.subheader("Model Hyperparameters")
        n_estimators = st.sidebar.number_input("n_estimators", 50, 2000, step=50, value=200)
        learning_rate = st.sidebar.number_input("learning_rate", 0.001, 1.0, step=0.001, value=0.1)
        num_leaves = st.sidebar.number_input("num_leaves", 8, 256, step=4, value=31)
        if st.sidebar.button("Classify", key="classify_lgbm"):
            st.subheader("LightGBM Results")
            model = LGBMClassifier(n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves, class_weight=('balanced' if apply_class_weights else None), random_state=seed)
            model = maybe_grid_search(model, classifier, quick_grid, cv_folds, X_train, y_train)
            if enable_cv:
                cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
                scores = cross_val_score(model, X, y, cv=cv, scoring='f1', n_jobs=-1)
                st.info(f"CV F1: {scores.mean():.3f} ± {scores.std():.3f}")
            model.fit(X_train, y_train)
            y_scores = get_probabilities(model, X_test)
            if optimize_threshold:
                threshold = find_best_threshold(y_test, y_scores, objective=objective, fn_weight=fn_weight)
            y_pred = (y_scores >= threshold).astype(int)
            show_results(y_test, y_scores, y_pred, metrics, model, X_test, class_names, threshold, normalize_cm, feature_names)
        

def show_results(y_true, y_scores, y_pred, metric_list, model, x_test, class_names, threshold, normalize_cm, feature_names):
    metrics_tab, curves_tab, cm_tab, fi_tab, preds_tab, thresh_tab = st.tabs([
        "Metrics", "Curves", "Confusion Matrix", "Feature Importance", "Predictions", "Threshold Analysis"
    ])

    with metrics_tab:
        st.write({
            'accuracy': round(accuracy_score(y_true, y_pred), 4),
            'precision': round(precision_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
            'recall': round(recall_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
            'f1': round(f1_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
            'roc_auc': round(roc_auc_score(y_true, y_scores), 4)
        })
    with curves_tab:
        if "ROC Curve" in metric_list:
            fpr, tpr, _ = roc_curve(y_true, y_scores)
            roc_auc = auc(fpr, tpr)
            fig, ax = plt.subplots()
            ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC (AUC={roc_auc:.2f})')
            ax.plot([0, 1], [0, 1], color='navy', lw=1, linestyle='--')
            ax.set_xlabel('FPR')
            ax.set_ylabel('TPR')
            ax.legend(loc="lower right")
            st.pyplot(fig); plt.close()
        if "Precision-Recall Curve" in metric_list:
            precision, recall, _ = precision_recall_curve(y_true, y_scores)
            pr_auc = auc(recall, precision)
            fig, ax = plt.subplots()
            ax.plot(recall, precision, color='blue', lw=2, label=f'PR (AUC={pr_auc:.2f})')
            ax.set_xlabel('Recall'); ax.set_ylabel('Precision'); ax.legend(loc="lower left")
            st.pyplot(fig); plt.close()
    with cm_tab:
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots()
        if normalize_cm:
            cm_disp = cm.astype('float') / (cm.sum(axis=1, keepdims=True) + 1e-12)
            sns.heatmap(cm_disp, annot=True, fmt='.2f', cmap='Reds', xticklabels=class_names, yticklabels=class_names, ax=ax)
        else:
            sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
        st.pyplot(fig); plt.close()
    with fi_tab:
        show_feature_importance(model, feature_names, x_test, y_true)
    with preds_tab:
        show_predictions_table(x_test, y_true, y_scores, y_pred, threshold)
    with thresh_tab:
        plot_threshold_curves(y_true, y_scores)

def get_probabilities(model, x):
    """Return positive-class probability or a [0,1] score for binary classifiers."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(x)
        smin, smax = np.min(scores), np.max(scores)
        return (scores - smin) / (smax - smin + 1e-12)
    return model.predict(x)

@st.cache_data(persist=True)
def split(X, y, test_size=0.3, seed=0):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    return X_train, X_test, y_train, y_test

@st.cache_data(persist=True)
def load_raw():
    return pd.read_csv("mushrooms.csv")

@st.cache_data(persist=True)
def prepare_data(df: pd.DataFrame, encoding: str, drop_cols=None):
    # y: poisonous=1, edible=0
    y_raw = df['type']
    if y_raw.dtype == 'O':
        y = (y_raw == 'p').astype(int)
        class_names = ['edible', 'poisonous']
    else:
        y = y_raw.astype(int)
        class_names = ['class 0', 'class 1']
    X_raw = df.drop(columns=['type'])
    if drop_cols:
        X_raw = X_raw.drop(columns=[c for c in drop_cols if c in X_raw.columns], errors='ignore')
    if encoding == 'Label':
        encoder = LabelEncoder()
        X = X_raw.apply(lambda col: encoder.fit_transform(col.astype(str)))
    else:
        X = pd.get_dummies(X_raw.astype(str), drop_first=True)
    feature_names = list(X.columns)
    return X, y, feature_names, class_names

def plot_threshold_curves(y_true, y_scores):
    thresholds = np.linspace(0, 1, 101)
    precisions, recalls, f1s = [], [], []
    for t in thresholds:
        yp = (y_scores >= t).astype(int)
        precisions.append(precision_score(y_true, yp, pos_label=1, zero_division=0))
        recalls.append(recall_score(y_true, yp, pos_label=1, zero_division=0))
        f1s.append(f1_score(y_true, yp, pos_label=1, zero_division=0))
    fig, ax = plt.subplots()
    ax.plot(thresholds, precisions, label='Precision')
    ax.plot(thresholds, recalls, label='Recall')
    ax.plot(thresholds, f1s, label='F1')
    ax.set_xlabel('Threshold'); ax.set_ylabel('Score'); ax.legend()
    st.pyplot(fig); plt.close()

def show_feature_importance(model, feature_names, X, y):
    # Native importances
    try:
        if hasattr(model, 'feature_importances_'):
            vals = model.feature_importances_
            imp_df = pd.DataFrame({'feature': feature_names, 'importance': vals}).sort_values('importance', ascending=False).head(20)
            st.write('Top features (native importance)')
            st.bar_chart(imp_df.set_index('feature'))
        elif hasattr(model, 'coef_'):
            coef = np.ravel(model.coef_)
            imp_df = pd.DataFrame({'feature': feature_names, 'coef': coef}).assign(abs_coef=lambda d: d['coef'].abs()).sort_values('abs_coef', ascending=False).head(20)
            st.write('Top features (absolute coefficients)')
            st.bar_chart(imp_df.set_index('feature')['abs_coef'])
    except Exception:
        pass
    # Permutation importance (on demand)
    if st.button('Compute permutation importance (slow)'):
        try:
            result = permutation_importance(model, X, y, n_repeats=5, random_state=0, n_jobs=-1)
            imp_df = pd.DataFrame({'feature': feature_names, 'importance': result.importances_mean}).sort_values('importance', ascending=False).head(20)
            st.write('Top features (permutation importance)')
            st.bar_chart(imp_df.set_index('feature'))
        except Exception as e:
            st.warning(f'Permutation importance failed: {e}')

def show_predictions_table(X, y_true, y_scores, y_pred, threshold, max_rows=20):
    df_show = pd.DataFrame(X).copy()
    df_show['true'] = y_true.values if hasattr(y_true, 'values') else y_true
    df_show['score'] = y_scores
    df_show['pred'] = y_pred
    df_show['threshold'] = threshold
    st.dataframe(df_show.head(max_rows))

def find_best_threshold(y_true, y_scores, objective='F1', fn_weight=5.0):
    thresholds = np.linspace(0, 1, 1001)
    best_t, best_val = 0.5, -1.0
    for t in thresholds:
        yp = (y_scores >= t).astype(int)
        if objective == 'F1':
            val = f1_score(y_true, yp, pos_label=1, zero_division=0)
        else:
            tn, fp, fn, tp = confusion_matrix(y_true, yp).ravel()
            # Lower cost is better; convert to score by negating
            val = -(fp + fn_weight * fn)
        if val > best_val:
            best_val, best_t = val, t
    return float(best_t)

def maybe_grid_search(model, classifier_name, do_grid, cv_folds, X, y):
    if not do_grid:
        return model
    try:
        from sklearn.model_selection import GridSearchCV
        param_grid = {}
        if classifier_name == "Support Vector Machine (SVM)":
            param_grid = {"C": [0.1, 1, 10], "kernel": ["rbf", "linear"]}
        elif classifier_name == "Logistic Regression":
            param_grid = {"C": [0.1, 1, 10]}
        elif classifier_name == "Random Forest":
            param_grid = {"n_estimators": [200, 500], "max_depth": [None, 10, 20]}
        elif classifier_name == "k-Nearest Neighbors":
            param_grid = {"n_neighbors": [3, 5, 11], "weights": ["uniform", "distance"]}
        elif classifier_name == "LightGBM" and LIGHTGBM_AVAILABLE:
            param_grid = {"num_leaves": [15, 31], "learning_rate": [0.05, 0.1], "n_estimators": [200, 400]}
        if param_grid:
            gs = GridSearchCV(model, param_grid, cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=0), scoring='f1', n_jobs=-1)
            gs.fit(X, y)
            st.info(f"Best params from grid search: {gs.best_params_}")
            return gs.best_estimator_
    except Exception as e:
        st.warning(f"Grid search skipped due to error: {e}")
    return model

if __name__ == "__main__":
    main()