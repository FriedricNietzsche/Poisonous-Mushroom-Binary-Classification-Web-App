import streamlit as st 
import pandas as pd 
import numpy as np 
from sklearn.svm import SVC 
from sklearn.linear_model import LogisticRegression 
from sklearn.ensemble import RandomForestClassifier 
from sklearn.preprocessing import LabelEncoder 
from sklearn.model_selection import train_test_split 
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, auc
from sklearn.metrics import precision_score, recall_score, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    st.title("Binary Classification Web App - Poisonous Mushrooms")
    st.sidebar.title("Binary Classification Web app")
    st.markdown("Are your mushrooms edible or poisonous? 🍄")
    st.sidebar.markdown("Are your mushrooms edible or poisonous? 🍄")
    
    df = load_data()

    if st.sidebar.checkbox("Show raw data", False):
        st.subheader("Mushroom Data Set (Classification)")
        st.write(df)
    
    X_train, X_test, y_train, y_test = split(df)
    class_names = ['edible','poisonous']
    st.sidebar.subheader("Choose Classifier")
    classifier = st.sidebar.selectbox("Classifier",("Support Vector Machine (SVM)", "Logistic Regression", "Random Forest"))

    if classifier == "Support Vector Machine (SVM)":
        st.sidebar.subheader("Model Hyperparameters")
        C = st.sidebar.number_input("C (Regularization parameter)", 0.01,10.0,step=0.01,key='C')
        kernel = st.sidebar.radio("Kernel", ("rbf","linear"),key="kernel")
        gamma = st.sidebar.radio("Gamma (Kernel Coefficient)",("scale","auto"),key = "gamma")
        metrics = st.sidebar.multiselect("What metrics to plot?", ("Confusion Matrix","ROC Curve","Precision-Recall Curve"))

        if st.sidebar.button("Classify",key="classify_svm"):
            st.subheader("Support Vector Machine (SVM) Results")
            model = SVC(C=C, kernel = kernel, gamma=gamma, probability=True)
            model.fit(X_train,y_train)
            accuracy = model.score(X_test,y_test)
            y_pred = model.predict(X_test)
            st.write("Accuracy: ",accuracy)
            st.write("Precision: ",precision_score(y_test,y_pred, labels = class_names))
            st.write("Recall: ",  recall_score(y_test,y_pred, labels = class_names))
            plot_metrics(metrics,model,X_test,y_test,class_names)

    elif classifier == "Logistic Regression":
        st.sidebar.subheader("Model Hyperparameters")
        C = st.sidebar.number_input("C (Regularization parameter)", 0.01,10.0,step=0.01,key='C_LR')
        max_iter = st.sidebar.slider("Maxmium number of iterations",100,500,key="max_iter")
        metrics = st.sidebar.multiselect("What metrics to plot?", ("Confusion Matrix","ROC Curve","Precision-Recall Curve"))

        if st.sidebar.button("Classify",key="classify_lr"):
            st.subheader("Logistic Regression Results")
            model = LogisticRegression(C=C,max_iter = max_iter)
            model.fit(X_train,y_train)
            accuracy = model.score(X_test,y_test)
            y_pred = model.predict(X_test)
            st.write("Accuracy: ",accuracy)
            st.write("Precision: ",precision_score(y_test,y_pred, labels = class_names))
            st.write("Recall: ",  recall_score(y_test,y_pred, labels = class_names))
            plot_metrics(metrics,model,X_test,y_test,class_names)
    else:
        st.sidebar.subheader("Model Hyperparameters")
        n_estimators = st.sidebar.number_input("The number of trees in the forest", 100,5000,step=10,key="n_estimators")
        max_depth = st.sidebar.number_input("The maximum depth of the tree",1,20,step=1,key="max_depth")
        bootstrap = st.sidebar.radio("Bootstrap Samples when building trees",("True","False"),key="bootstrap")
        metrics = st.sidebar.multiselect("What metrics to plot?", ("Confusion Matrix","ROC Curve","Precision-Recall Curve"))

        if st.sidebar.button("Classify",key="classify_rf"):
            st.subheader("Random Forest Results")
            bootstrap_bool = True if bootstrap == "True" else False
            model = RandomForestClassifier(n_estimators=n_estimators,max_depth=max_depth,bootstrap=bootstrap_bool,n_jobs=-1)
            model.fit(X_train,y_train)
            accuracy = model.score(X_test,y_test)
            y_pred = model.predict(X_test)
            st.write("Accuracy: ",accuracy)
            st.write("Precision: ",precision_score(y_test,y_pred, labels = class_names))
            st.write("Recall: ",  recall_score(y_test,y_pred, labels = class_names))
            plot_metrics(metrics,model,X_test,y_test,class_names)
        

def plot_metrics(metric_list, model, x_test, y_test, class_names):
    if "Confusion Matrix" in metric_list:
        st.subheader("Confusion Matrix")
        y_pred = model.predict(x_test)
        cm = confusion_matrix(y_test, y_pred)
        
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', 
                    xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        st.pyplot(fig)
        plt.close()
        
    if "ROC Curve" in metric_list:
        st.subheader("ROC Curve")
        y_pred_proba = model.predict_proba(x_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        fig, ax = plt.subplots()
        ax.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.2f})')
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('Receiver Operating Characteristic')
        ax.legend(loc="lower right")
        st.pyplot(fig)
        plt.close()
        
    if "Precision-Recall Curve" in metric_list:
        st.subheader("Precision-Recall Curve")
        y_pred_proba = model.predict_proba(x_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
        pr_auc = auc(recall, precision)
        
        fig, ax = plt.subplots()
        ax.plot(recall, precision, color='blue', lw=2,
                label=f'PR curve (AUC = {pr_auc:.2f})')
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curve')
        ax.legend(loc="lower left")
        st.pyplot(fig)
        plt.close()

@st.cache_data(persist=True)
def split(df):
    y = df.type
    x = df.drop(columns=['type'])
    X_train, X_test, y_train, y_test = train_test_split(x,y,test_size = 0.3,random_state=0)
    return X_train, X_test, y_train, y_test

@st.cache_data(persist=True)
def load_data():
    df = pd.read_csv("mushrooms.csv")
    encoder = LabelEncoder()
    for col in df.columns:
        df[col] = encoder.fit_transform(df[col])
    return df

if __name__ == "__main__":
    main()