import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.figure_factory as ff
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# Classification Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

# Page Configuration
st.set_page_config(
    page_title="upGrad Student Churn Analysis",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# App Header
st.title("🎓 upGrad Student Churn Analysis Dashboard")
st.markdown("Analyze student data interactively, view exploratory data analytics, and predict student churn risk.")

# Sidebar Upload Section
st.sidebar.header("Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload your CSV dataset", type=["csv"])

if uploaded_file is not None:
    @st.cache_data
    def load_data(file):
        return pd.read_csv(file)
    
    df = load_data(uploaded_file)
    st.sidebar.success("Dataset Uploaded Successfully")

    # Tabs for navigation
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Dataset Overview", "📈 Exploratory Data Analysis", "🤖 Machine Learning Prediction", "📋 Business Insights"])

    with tab1:
        st.subheader("Dataset Overview & Summary")
        
        # Metrics Overview
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Rows", df.shape[0])
        col2.metric("Total Columns", df.shape[1])
        col3.metric("Duplicate Rows", df.duplicated().sum())
        col4.metric("Missing Values", int(df.isna().sum().sum()))

        st.markdown("---")
        st.subheader("Raw Data Preview")
        st.dataframe(df, use_container_width=True, height=400)
        st.markdown("---")
        st.subheader("Statistical Summary")
        st.dataframe(df.describe(), use_container_width=True)

    with tab2:
        st.subheader("Exploratory Data Analysis (EDA)")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

        if len(numeric_cols) > 1:
            st.markdown("### Correlation Heatmap")
            corr = df[numeric_cols].corr()
            fig_corr = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale="RdBu_r", origin="lower")
            st.plotly_chart(fig_corr, use_container_width=True)

        if numeric_cols:
            st.markdown("### Distribution Plot")
            selected_num_col = st.selectbox("Select Numeric Column for Distribution", numeric_cols)
            fig_dist = px.histogram(df, x=selected_num_col, marginal="box", color_discrete_sequence=['#3366cc'])
            st.plotly_chart(fig_dist, use_container_width=True)

        if categorical_cols:
            st.markdown("### Categorical Analysis")
            selected_cat_col = st.selectbox("Select Categorical Column", categorical_cols)
            cat_df = df[selected_cat_col].value_counts().reset_index()
            cat_df.columns = [selected_cat_col, 'Count']
            fig_cat = px.bar(cat_df, x=selected_cat_col, y='Count', color_discrete_sequence=['#ff7f0e'])
            st.plotly_chart(fig_cat, use_container_width=True)

    with tab3:
        st.subheader("Student Churn Prediction & Modeling")
        st.markdown("Select your target column (e.g., `churn` or equivalent status) to train classification models.")
        
        target_col = st.selectbox("Select Target Column", df.columns.tolist(), index=len(df.columns)-1)
        
        if st.button("Train Classification Models"):
            try:
                model_df = df.dropna(subset=[target_col]).copy()
                
                # Preprocess features
                X = model_df.drop(columns=[target_col])
                y = model_df[target_col]
                
                # Encode categorical variables
                for col in X.select_dtypes(include=['object', 'category']).columns:
                    X[col] = LabelEncoder().fit_transform(X[col].astype(str))
                
                # Handle missing values
                X = X.fillna(X.mean(numeric_only=True))
                
                if y.dtype == 'object':
                    y = LabelEncoder().fit_transform(y.astype(str))

                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)

                models = {
                    "Logistic Regression": LogisticRegression(max_iter=1000),
                    "Decision Tree": DecisionTreeClassifier(),
                    "Random Forest": RandomForestClassifier(),
                    "K-Nearest Neighbors": KNeighborsClassifier(),
                    "Support Vector Machine": SVC()
                }

                results = []
                for name, model in models.items():
                    model.fit(X_train_scaled, y_train)
                    acc = model.score(X_test_scaled, y_test)
                    results.append({"Model": name, "Accuracy": round(acc * 100, 2)})

                results_df = pd.DataFrame(results)
                st.success("Models Trained Successfully!")
                st.dataframe(results_df, use_container_width=True)
                
                fig_model = px.bar(results_df, x="Model", y="Accuracy", color="Accuracy", text="Accuracy", color_continuous_scale="Blues")
                st.plotly_chart(fig_model, use_container_width=True)

            except Exception as e:
                st.error(f"Error training models: {e}")

    with tab4:
        st.subheader("📋 Project Action Plan & Business Insights")
        st.markdown("""
        * **Problem Statement:** Identify key indicators leading to student dropouts/churn within online or offline learning programs.
        * **Business Impact:** Early detection allows proactive intervention, improving student retention and course success rates.
        * **Next Steps for Presentation:** Include your architecture diagram, conclusion summary, and metrics corresponding to the upGrad evaluation rubric.
        """)

else:
    st.info("👆 Please upload your institute's student churn CSV dataset using the sidebar to begin.")