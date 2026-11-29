from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.express as px
from dotenv import load_dotenv

from src.data import load_or_create_data, TARGET, FEATURES
from src.training import train_models, load_artifacts, evaluate_models, predict_customer
from src.explain import explain_prediction
from src.copilot import retention_copilot, test_groq_connection

load_dotenv()
ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Bank Churn AI Copilot", page_icon="🏦", layout="wide")
st.title("🏦 Bank Churn AI Copilot")
st.caption("Machine Learning + Explainable AI + Generative AI | Local portfolio application")

@st.cache_data
def get_data():
    return load_or_create_data()

@st.cache_resource
def get_artifacts():
    return load_artifacts()

df = get_data()
artifacts = get_artifacts()
models = artifacts["models"]
selected_model = artifacts["best_model_name"]
model = models[selected_model]
metrics = artifacts["test_scores"]
threshold = artifacts["thresholds"][selected_model]

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Go to", [
        "Executive dashboard", "Predict customer churn",
        "Explain a prediction (SHAP)", "GenAI retention copilot",
        "Model evaluation", "Dataset explorer"
    ])
    st.divider()
    st.caption("Public educational dataset • Not live bank data • Decision-support demo only.")
    if st.button("Retrain models"):
        with st.spinner("Training and evaluating models..."):
            train_models(force=True)
        get_artifacts.clear()
        st.success("Models retrained.")
        st.rerun()

if page == "Executive dashboard":
    st.subheader("Customer portfolio overview")
    churn_rate = float(df[TARGET].mean())
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total customers", f"{len(df):,}")
    c2.metric("Churn rate", f"{churn_rate:.1%}")
    c3.metric("Customers churned", f"{int(df[TARGET].sum()):,}")
    c4.metric("Selected model", selected_model)
    a,b = st.columns(2)
    with a:
        counts = df[TARGET].value_counts().rename(index={0:"Stayed",1:"Churned"}).rename_axis("Status").reset_index(name="Customers")
        st.plotly_chart(px.pie(counts, names="Status", values="Customers", hole=.45, title="Customer status"), use_container_width=True)
    with b:
        geo = df.groupby("geography", as_index=False)[TARGET].mean()
        geo["Churn rate (%)"] = geo[TARGET]*100
        st.plotly_chart(px.bar(geo, x="geography", y="Churn rate (%)", title="Churn rate by geography", text_auto=".1f"), use_container_width=True)
    age = df.copy()
    age["Age group"] = pd.cut(age["age"], bins=[17,25,35,45,55,65,100], labels=["18–25","26–35","36–45","46–55","56–65","65+"])
    age_summary = age.groupby("Age group", observed=False)[TARGET].mean().mul(100).reset_index(name="Churn rate (%)")
    st.plotly_chart(px.bar(age_summary, x="Age group", y="Churn rate (%)", title="Churn rate by age group"), use_container_width=True)

elif page == "Predict customer churn":
    st.subheader("Predict churn risk")
    st.write("Enter a customer's profile. The model returns a probability estimate, not a certainty.")
    with st.form("customer_form"):
        c1,c2,c3 = st.columns(3)
        with c1:
            credit_score = st.number_input("Credit score", 350, 850, 650)
            geography = st.selectbox("Geography", ["France","Germany","Spain"])
            gender = st.selectbox("Gender", ["Female","Male"])
            age = st.slider("Age", 18, 85, 38)
        with c2:
            tenure = st.slider("Tenure (years)", 0, 10, 5)
            balance = st.number_input("Account balance", 0.0, 300000.0, 75000.0, step=1000.0)
            num_of_products = st.selectbox("Number of products", [1,2,3,4])
        with c3:
            has_cr_card = st.selectbox("Has credit card?", [1,0], format_func=lambda x:"Yes" if x else "No")
            is_active_member = st.selectbox("Active member?", [1,0], format_func=lambda x:"Yes" if x else "No")
            estimated_salary = st.number_input("Estimated salary", 0.0, 250000.0, 80000.0, step=1000.0)
        submitted = st.form_submit_button("Predict churn", type="primary")
    if submitted:
        customer = {
            "credit_score":credit_score, "geography":geography, "gender":gender,
            "age":age, "tenure":tenure, "balance":balance,
            "num_of_products":num_of_products, "has_cr_card":has_cr_card,
            "is_active_member":is_active_member, "estimated_salary":estimated_salary
        }
        prob = predict_customer(model, customer)
        risk = "High" if prob >= threshold else "Review"
        x,y = st.columns(2)
        x.metric("Churn probability", f"{prob:.1%}")
        y.metric("Risk band", risk)
        st.progress(float(prob))
        st.caption(f"Optimized decision threshold (F2 objective): {threshold:.3f}. The threshold is a review flag, not an automatic banking decision.")
        st.session_state["customer"] = customer
        st.session_state["probability"] = prob
        st.session_state["model_name"] = selected_model
        st.success("Prediction saved for the SHAP and GenAI pages.")

elif page == "Explain a prediction (SHAP)":
    st.subheader("Explain model predictions")
    customer = st.session_state.get("customer")
    prob = st.session_state.get("probability")
    if customer is None:
        st.info("Make a prediction first, or load the example customer below.")
        if st.button("Load example customer"):
            customer = {"credit_score":590,"geography":"Germany","gender":"Female","age":54,"tenure":2,"balance":145000.0,"num_of_products":1,"has_cr_card":1,"is_active_member":0,"estimated_salary":65000.0}
            st.session_state["customer"] = customer
            st.session_state["probability"] = predict_customer(model, customer)
            st.rerun()
    else:
        st.write(f"Selected model: **{st.session_state.get('model_name', selected_model)}** | Predicted churn probability: **{prob:.1%}**")
        try:
            chart, explanation = explain_prediction(model, customer, df)
            st.pyplot(chart, clear_figure=True)
            st.markdown(explanation)
        except Exception as exc:
            st.warning(f"SHAP explanation could not be generated: {exc}")
            st.info("Install all requirements and retry. The rest of the application remains usable.")

elif page == "GenAI retention copilot":
    st.subheader("🤖 GenAI Retention Copilot")
    if st.button("Test Groq API connection"):
        with st.spinner("Checking Groq API key and model access..."):
            ok, message = test_groq_connection()
        if ok:
            st.success(f"Groq API connected: {message}")
        else:
            st.error(message)
    customer = st.session_state.get("customer")
    prob = st.session_state.get("probability")
    if customer is None:
        st.info("Make a customer prediction first, or load a demo profile.")
        if st.button("Load demo profile"):
            customer = {"credit_score":590,"geography":"Germany","gender":"Female","age":54,"tenure":2,"balance":145000.0,"num_of_products":1,"has_cr_card":1,"is_active_member":0,"estimated_salary":65000.0}
            st.session_state["customer"] = customer
            st.session_state["probability"] = predict_customer(model, customer)
            st.rerun()
    else:
        st.json({"customer":customer, "predicted_churn_probability":round(float(prob),4)})
        if st.button("Generate retention plan", type="primary"):
            with st.spinner("Generating responsible retention recommendations..."):
                answer, mode = retention_copilot(customer, float(prob))
            st.markdown(answer)
            st.caption(f"Response source: {mode}")
    st.caption("For real LLM responses, configure GROQ_API_KEY in .env. Without it, a local rule-based fallback is used.")

elif page == "Model evaluation":
    st.subheader("Compare classification models")
    comparison = pd.DataFrame(metrics).T.reset_index(names="Model")
    st.dataframe(comparison.style.format({c:"{:.3f}" for c in comparison.columns if c!="Model"}), use_container_width=True)
    st.bar_chart(comparison.set_index("Model")[["precision","recall","f1","roc_auc"]])
    st.info(f"Best model selected by mean cross-validation ROC-AUC: {selected_model}")
    st.write("Cross-validation (training partition only)")
    cv_table = pd.DataFrame({
        name: {metric: f"{values[metric]['mean']:.3f} ± {values[metric]['std']:.3f}"
               for metric in values}
        for name, values in artifacts["cv_scores"].items()
    }).T
    st.dataframe(cv_table, use_container_width=True)
    st.caption("Thresholds were selected from training-only out-of-fold probabilities using F2 score. Final test metrics are reported once on the held-out test set.")
    st.warning("This is a public educational benchmark, not confidential/live bank data. Results do not establish performance on a production bank population.")

elif page == "Dataset explorer":
    st.subheader("Dataset explorer")
    st.write("Preview")
    st.dataframe(df.head(100), use_container_width=True)
    a,b,c = st.columns(3)
    a.metric("Rows", len(df))
    b.metric("Columns", len(df.columns))
    c.metric("Missing values", int(df.isna().sum().sum()))
    st.write("Data types")
    st.dataframe(df.dtypes.astype(str).rename("dtype"))
    st.write("Target distribution")
    st.dataframe(df[TARGET].value_counts().rename(index={0:"Stayed",1:"Churned"}))
    st.download_button("Download dataset CSV", df.to_csv(index=False), "bank_customer_churn_public.csv", "text/csv")
