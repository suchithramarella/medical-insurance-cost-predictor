"""
app.py
------
Streamlit front-end for the Medical Insurance Cost Prediction System.

Pages:
 - Login              simple username/password gate (demo only, not
                       production-grade auth)
 - Home                project description
 - Predict             input form -> prediction result card -> auto-saves
                       to MySQL + generates a PDF report
 - Prediction History  search / delete / export records from MySQL
 - Analytics Dashboard charts from images/ + live charts from DB history
 - About / Contact     static info pages

Run with:  streamlit run app.py
"""

import os

import joblib
import pandas as pd
import streamlit as st

from predict import InsurancePredictor
from utils import generate_pdf_report

# Using the SQLite version by default (zero setup required).
# To switch to MySQL instead, change this import to:
#   from database.database import InsuranceDatabase
try:
    from database.database_sqlite import InsuranceDatabase
    DB_MODULE_AVAILABLE = True
except ImportError:
    DB_MODULE_AVAILABLE = False

IMAGES_DIR = "images"
REPORTS_DIR = "reports"

# ----------------------------------------------------------------- PAGE CONFIG
st.set_page_config(
    page_title="Medical Insurance Cost Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------- SESSION STATE
defaults = {
    "logged_in": False,
    "username": "",
    "dark_mode": True,
    "last_prediction": None,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ----------------------------------------------------------------- THEME
def inject_theme_css():
    if st.session_state.dark_mode:
        bg, card, text, accent = "#0e1117", "#161b22", "#f0f2f6", "#4da6ff"
    else:
        bg, card, text, accent = "#ffffff", "#f4f6f8", "#1a1a1a", "#0066cc"

    st.markdown(
        f"""
        <style>
        .stApp {{ background-color: {bg}; color: {text}; }}
        .metric-card {{
            background-color: {card};
            padding: 1.2rem;
            border-radius: 12px;
            border: 1px solid {accent}33;
            text-align: center;
        }}
        .metric-card h2 {{ color: {accent}; margin-bottom: 0.2rem; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_theme_css()


# ----------------------------------------------------------------- CACHED RESOURCES
@st.cache_resource
def get_predictor():
    return InsurancePredictor()


@st.cache_resource
def get_db():
    if not DB_MODULE_AVAILABLE:
        return None
    try:
        return InsuranceDatabase()
    except Exception as e:
        st.sidebar.warning(f"Database unavailable: {e}")
        return None


# ----------------------------------------------------------------- LOGIN PAGE
def login_page():
    st.title("🔐 Login")
    st.caption("Demo authentication — any non-empty username/password works.")
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Log In")
        if submitted:
            if username and password:
                st.session_state.logged_in = True
                st.session_state.username = username
                st.rerun()
            else:
                st.error("Please enter both a username and password.")


# ----------------------------------------------------------------- HOME PAGE
def home_page():
    st.title("🩺 Medical Insurance Cost Prediction System")
    st.markdown(
        """
        Welcome! This system uses a machine learning model trained on the
        **Medical Cost Personal Dataset** to estimate a person's medical
        insurance charges from their demographic and lifestyle information.

        ### What it does
        - Predicts **estimated insurance cost** from age, sex, BMI, children,
          smoking status, and region
        - Classifies the result into **Low / Medium / High risk**
        - Stores every prediction in a MySQL history table
        - Generates a downloadable **PDF report** per prediction
        - Visualizes dataset trends on the Analytics page

        Use the sidebar to navigate to **Predict** and try it out.
        """
    )

    predictor = get_predictor()
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f'<div class="metric-card"><h2>{predictor.best_model_name}</h2>Best Model</div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><h2>{predictor.r2:.3f}</h2>R² Score</div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="metric-card"><h2>7</h2>Input Features</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------- PREDICT PAGE
def predict_page():
    st.title("💡 Insurance Prediction")
    predictor = get_predictor()
    db = get_db()

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input("Full Name")
            age = st.number_input("Age", min_value=18, max_value=100, value=30)
            gender = st.selectbox("Gender", ["male", "female"])
            bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0, step=0.1)
        with col2:
            children = st.number_input("Number of Children", min_value=0, max_value=10, value=0)
            smoker = st.selectbox("Smoking Status", ["no", "yes"])
            region = st.selectbox("Region", ["southwest", "southeast", "northwest", "northeast"])

        submitted = st.form_submit_button("Predict", use_container_width=True)

    if submitted:
        result = predictor.predict(age, gender, bmi, children, smoker, region)
        st.session_state.last_prediction = {
            "name": name or "Anonymous",
            "age": age, "gender": gender, "bmi": bmi,
            "children": children, "smoker": smoker, "region": region,
            **result,
        }

        # Auto-save to MySQL
        if db:
            try:
                db.insert_prediction(
                    name or "Anonymous", age, gender, bmi, children, smoker, region,
                    result["predicted_cost"],
                )
                st.toast("Saved to prediction history ✅")
            except Exception as e:
                st.warning(f"Could not save to database: {e}")
        else:
            st.info("Database not connected — prediction shown but not stored. See database/database.py setup instructions.")

    if st.session_state.last_prediction:
        r = st.session_state.last_prediction
        st.subheader("Prediction Result")
        c1, c2, c3 = st.columns(3)
        c1.markdown(f'<div class="metric-card"><h2>${r["predicted_cost"]:,.2f}</h2>Estimated Cost</div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metric-card"><h2>{r["risk_category"]}</h2>Risk Category</div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="metric-card"><h2>{r["confidence"]}</h2>Model Confidence</div>', unsafe_allow_html=True)

        colA, colB = st.columns(2)
        with colA:
            if st.button("📄 Generate PDF Report"):
                try:
                    path = generate_pdf_report(
                        patient=r, predicted_cost=r["predicted_cost"],
                        risk=r["risk_category"], confidence=r["confidence"],
                        output_dir=REPORTS_DIR,
                    )
                    with open(path, "rb") as f:
                        st.download_button("⬇️ Download PDF", f, file_name=os.path.basename(path))
                except ImportError as e:
                    st.error(str(e))


# ----------------------------------------------------------------- HISTORY PAGE
def history_page():
    st.title("📜 Prediction History")
    db = get_db()
    if not db:
        st.warning("Database not connected. Configure MySQL to use this page (see database/database.py).")
        return

    search = st.text_input("🔍 Search by name")
    records = db.fetch_all(search_term=search if search else None)

    if not records:
        st.info("No predictions found yet.")
        return

    df = pd.DataFrame(records)
    st.dataframe(df, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        delete_id = st.number_input("Record ID to delete", min_value=0, step=1)
        if st.button("🗑️ Delete Record"):
            if db.delete_record(int(delete_id)):
                st.success(f"Deleted record {delete_id}")
                st.rerun()
            else:
                st.error("No record with that ID.")
    with col2:
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Export History as CSV", csv, file_name="prediction_history.csv", mime="text/csv")


# ----------------------------------------------------------------- ANALYTICS PAGE
def analytics_page():
    st.title("📊 Analytics Dashboard")

    metrics_path = os.path.join("models", "metrics.pkl")
    if os.path.exists(metrics_path):
        blob = joblib.load(metrics_path)
        st.subheader("Model Performance Comparison")
        metrics_df = pd.DataFrame(blob["metrics"]).T
        st.dataframe(metrics_df.style.highlight_max(subset=["r2"], color="#2e7d32"), use_container_width=True)

    st.subheader("Dataset Visualizations")
    chart_files = [
        ("correlation_heatmap.png", "Correlation Heatmap"),
        ("bmi_distribution.png", "BMI Distribution"),
        ("age_distribution.png", "Age Distribution"),
        ("charges_distribution.png", "Charges Distribution"),
        ("smoker_vs_charges.png", "Smoker vs Charges"),
        ("region_analysis.png", "Region Analysis"),
        ("feature_importance.png", "Feature Importance"),
    ]
    cols = st.columns(2)
    for i, (filename, caption) in enumerate(chart_files):
        path = os.path.join(IMAGES_DIR, filename)
        if os.path.exists(path):
            cols[i % 2].image(path, caption=caption, use_container_width=True)
    st.caption("Charts are generated by train_model.py and saved to the images/ folder.")


# ----------------------------------------------------------------- ABOUT / CONTACT
def about_page():
    st.title("ℹ️ About")
    st.markdown(
        """
        This project was built as an end-to-end demonstration of a machine
        learning system: data cleaning, EDA, model comparison, a Streamlit
        UI, MySQL persistence, and PDF reporting.

        Built with Python, scikit-learn, Streamlit, and MySQL.
        """
    )


def contact_page():
    st.title("📬 Contact")
    with st.form("contact_form"):
        name = st.text_input("Name")
        email = st.text_input("Email")
        message = st.text_area("Message")
        if st.form_submit_button("Send"):
            st.success("Thanks! This demo form doesn't send real messages — wire it up to an email API if needed.")


# ----------------------------------------------------------------- MAIN
def main():
    if not st.session_state.logged_in:
        login_page()
        return

    with st.sidebar:
        st.markdown(f"### 👋 Welcome, {st.session_state.username}")
        st.session_state.dark_mode = st.toggle("🌙 Dark Mode", value=st.session_state.dark_mode)
        page = st.radio(
            "Navigate",
            ["Home", "Predict", "Prediction History", "Analytics Dashboard", "About", "Contact"],
        )
        if st.button("Log Out"):
            st.session_state.logged_in = False
            st.rerun()

    inject_theme_css()  # re-apply in case toggle changed

    pages = {
        "Home": home_page,
        "Predict": predict_page,
        "Prediction History": history_page,
        "Analytics Dashboard": analytics_page,
        "About": about_page,
        "Contact": contact_page,
    }
    pages[page]()


if __name__ == "__main__":
    main()
