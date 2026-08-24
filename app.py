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

                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,stratify=y,random_state=42)
                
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
        st.subheader("💡 Prescriptive Recommendation Engine & Advisor Intervention")
        
        st.markdown("""
        Select a student record or input custom parameters below to generate **real-time risk scoring, 
        root-cause diagnosis, and a personalized retention action plan**.
        """)
        
        # ------------------ Interactive What-If Simulator ------------------
        st.markdown("### 🔍 Student Risk Simulator & Diagnostic")
        
        col_sim1, col_sim2, col_sim3 = st.columns(3)
        
        with col_sim1:
            sim_att = st.slider("Lecture Attendance (%)", 0, 100, 48)
            sim_quiz = st.slider("Average Quiz Score (%)", 0, 100, 42)
        with col_sim2:
            sim_assignments = st.slider("Assignments Submitted", 0, 25, 4)
            sim_hours = st.slider("Video Watch Hours", 0.0, 100.0, 15.0)
        with col_sim3:
            sim_doubts = st.slider("Doubt Sessions Attended", 0, 10, 1)
            sim_fee = st.selectbox("Tuition Fee Status", ["Paid", "Partial", "Pending"])

        # ------------------ Prescriptive Diagnostic Logic ------------------
        st.markdown("---")
        st.markdown("### 📋 Prescribed Counselor Action Plan")
        
        # Compute simulated risk score based on key weighted indicators
        risk_score = 0
        risk_factors = []
        recommended_actions = []
        
        # Rule 1: Attendance Check
        if sim_att < 60:
            risk_score += 35
            risk_factors.append(f"Critical Attendance Deficit: Currently at {sim_att}% (Target: ≥75%)")
            recommended_actions.append("📞 **Outreach Call:** Schedule an urgent mentor check-in to review scheduling bottlenecks.")
            recommended_actions.append("📅 **Catch-Up Plan:** Provide asynchronous lecture recordings with mandatory timestamped checks.")
        
        # Rule 2: Academic Performance Check
        if sim_quiz < 50 or sim_assignments < 8:
            risk_score += 35
            risk_factors.append(f"Academic Struggle: Average Quiz Score is {sim_quiz}% with only {sim_assignments} submissions")
            recommended_actions.append("🧑‍🏫 **Tutoring Support:** Assign 2 mandatory 1-on-1 Teaching Assistant (TA) doubt sessions.")
            recommended_actions.append("📝 **Remedial Assessment:** Issue a foundational revision assignment with extended deadline.")
            
        # Rule 3: Platform Disengagement Check
        if sim_hours < 25 or sim_doubts == 0:
            risk_score += 15
            risk_factors.append(f"Low Engagement: Only {sim_hours} hours watched and {sim_doubts} doubt sessions attended")
            recommended_actions.append("💬 **Nudge Triggers:** Enable automated SMS/WhatsApp weekly learning goal alerts.")
            
        # Rule 4: Financial Status Check
        if sim_fee in ["Partial", "Pending"]:
            risk_score += 15
            risk_factors.append(f"Financial Flag: Fee status is currently '{sim_fee}'")
            recommended_actions.append("💳 **Financial Aid Review:** Connect learner with student finance for flexible EMI restructuring.")
            
        # Normalize score
        churn_probability = min(risk_score, 98)
        
        # ------------------ Render Output Cards ------------------
        res_col1, res_col2 = st.columns([1, 2])
        
        with res_col1:
            if churn_probability >= 70:
                st.error(f"⚠️ **HIGH RISK OF CHURN**\n\n### Churn Probability: {churn_probability}%")
                st.metric(label="Urgency Level", value="Immediate (24–48 hrs)", delta="-High Risk", delta_color="inverse")
            elif churn_probability >= 40:
                st.warning(f"🟡 **MODERATE RISK**\n\n### Churn Probability: {churn_probability}%")
                st.metric(label="Urgency Level", value="Monitor (7 Days)", delta="-Watchlist", delta_color="off")
            else:
                st.success(f"✅ **SAFE / ACTIVE**\n\n### Churn Probability: {churn_probability}%")
                st.metric(label="Urgency Level", value="Routine Check-in", delta="+Good Standing")
                
        with res_col2:
            st.markdown("#### 🚨 Identified Risk Drivers:")
            if risk_factors:
                for factor in risk_factors: 
                    st.write(f"- {factor}")
            else:
                st.write("✨ *No significant risk markers detected. Student is on track for course completion.*")
                
            st.markdown("#### 🎯 Prescribed Interventions for Academic Advisors:")
            if recommended_actions:
                for action in recommended_actions:
                    st.write(f"- {action}")
            else:
                st.write("- Recommend advanced capstone tracks or peer-mentorship roles.")

else:
    st.info("ℹ️ Please upload your student churn CSV dataset using the sidebar to begin.")