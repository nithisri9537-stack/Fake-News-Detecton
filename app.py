import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="News Intelligence Dashboard",
    page_icon="📰",
    layout="wide"
)

# =========================================================
# LOAD DATASET AND MODEL
# =========================================================

df = pd.read_csv("dataset/news_dataset.csv")

model = joblib.load("model/fake_news_model.pkl")

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.main {
    background-color: #0e1117;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.hero {
    padding: 30px;
    border-radius: 20px;
    background: linear-gradient(135deg, #171c2b, #263452);
    border: 1px solid #39445c;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 42px;
    margin-bottom: 8px;
}

.hero p {
    font-size: 18px;
    color: #b9c2d4;
}

.card {
    padding: 22px;
    border-radius: 16px;
    background: #171b26;
    border: 1px solid #30394f;
    text-align: center;
}

.card-title {
    color: #aab3c5;
    font-size: 15px;
}

.card-value {
    font-size: 30px;
    font-weight: bold;
    margin-top: 7px;
}

.demo-box {
    padding: 20px;
    border-radius: 16px;
    background: #171b26;
    border: 1px solid #30394f;
    margin-top: 15px;
}

.footer {
    text-align: center;
    color: #8993a7;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("📰 News AI")

st.sidebar.markdown("---")

st.sidebar.write("### Dashboard")
st.sidebar.write("📊 Analytics")
st.sidebar.write("🔍 Fake News Detection")
st.sidebar.write("📚 Dataset")

st.sidebar.markdown("---")

st.sidebar.info(
    "AI-powered Fake News Detection\n\n"
    "Built using:\n"
    "• Python\n"
    "• NLP\n"
    "• Machine Learning\n"
    "• Streamlit"
)

# =========================================================
# HERO SECTION
# =========================================================

st.markdown("""
<div class="hero">

<h1>📰 News Intelligence Dashboard</h1>

<p>
AI-powered news analysis and fake news detection
using Natural Language Processing and Machine Learning.
</p>

</div>
""", unsafe_allow_html=True)

# =========================================================
# KPI STATISTICS
# =========================================================

total_news = len(df)

real_news = int(
    (df["label"].str.upper() == "REAL").sum()
)

fake_news = int(
    (df["label"].str.upper() == "FAKE").sum()
)

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.markdown(f"""
    <div class="card">

    <div class="card-title">
    📰 Total News
    </div>

    <div class="card-value">
    {total_news}
    </div>

    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown(f"""
    <div class="card">

    <div class="card-title">
    🟢 Real News
    </div>

    <div class="card-value">
    {real_news}
    </div>

    </div>
    """, unsafe_allow_html=True)

with col3:

    st.markdown(f"""
    <div class="card">

    <div class="card-title">
    🔴 Fake News
    </div>

    <div class="card-value">
    {fake_news}
    </div>

    </div>
    """, unsafe_allow_html=True)

with col4:

    st.markdown("""
    <div class="card">

    <div class="card-title">
    🤖 Technology
    </div>

    <div class="card-value">
    NLP + ML
    </div>

    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# =========================================================
# ANALYTICS
# =========================================================

st.subheader("📊 News Analytics")

chart_col1, chart_col2 = st.columns(2)

# ---------- PIE CHART ----------

with chart_col1:

    label_counts = (
        df["label"]
        .str.upper()
        .value_counts()
        .reset_index()
    )

    label_counts.columns = ["Label", "Count"]

    fig_pie = px.pie(
        label_counts,
        names="Label",
        values="Count",
        hole=0.45,
        title="REAL vs FAKE News Distribution"
    )

    fig_pie.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white"
    )

    st.plotly_chart(
        fig_pie,
        use_container_width=True
    )

# ---------- BAR CHART ----------

with chart_col2:

    fig_bar = px.bar(
        label_counts,
        x="Label",
        y="Count",
        title="News Classification",
        text="Count"
    )

    fig_bar.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white"
    )

    st.plotly_chart(
        fig_bar,
        use_container_width=True
    )

# =========================================================
# DEMO EXAMPLES
# =========================================================

st.markdown("---")

st.subheader("🎯 Try a Demo")

st.write(
    "Select a sample news article to automatically fill "
    "the prediction form."
)

demo_examples = {

    "Example 1 — Education Policy": {

        "title":
        "Government announces new education policy",

        "text":
        "The government announced a new education policy "
        "today to improve the quality of education and "
        "support students across the country."
    },

    "Example 2 — Renewable Energy": {

        "title":
        "Scientists publish study on renewable energy",

        "text":
        "Researchers published a study examining how "
        "renewable energy can help reduce environmental "
        "impact and improve sustainable development."
    },

    "Example 3 — Technology": {

        "title":
        "University launches artificial intelligence course",

        "text":
        "A university announced a new course covering "
        "artificial intelligence and modern machine "
        "learning technologies."
    },

    "Example 4 — False Claim Demo": {

        "title":
        "Scientists discover humans can live forever",

        "text":
        "Scientists have discovered that drinking only "
        "water allows humans to live forever without aging."
    }
}

selected_demo = st.selectbox(
    "Choose a demo example:",
    ["Select an example"] + list(demo_examples.keys())
)

if selected_demo != "Select an example":

    demo_title = demo_examples[selected_demo]["title"]

    demo_text = demo_examples[selected_demo]["text"]

else:

    demo_title = ""

    demo_text = ""

# =========================================================
# FAKE NEWS DETECTOR
# =========================================================

st.markdown("---")

st.subheader("🔍 AI Fake News Detector")

st.write(
    "Enter a news headline and article. "
    "The trained machine learning model will classify it "
    "as REAL or FAKE."
)

# =========================================================
# INPUT BOXES
# =========================================================

title = st.text_input(
    "📝 News Title",
    value=demo_title,
    placeholder="Enter the news headline..."
)

text = st.text_area(
    "📄 News Article",
    value=demo_text,
    placeholder="Paste the news article here...",
    height=180
)

# =========================================================
# PREDICT BUTTON
# =========================================================

predict_button = st.button(
    "🔍 Analyze News",
    use_container_width=True
)

# =========================================================
# PREDICTION
# =========================================================

if predict_button:

    if title.strip() == "" or text.strip() == "":

        st.warning(
            "⚠️ Please enter both the news title and article."
        )

    else:

        # Combine title and article
        news = title + " " + text

        # Prediction
        prediction = model.predict([news])[0]

        # Confidence
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba([news])[0]

            confidence = max(probabilities) * 100

        else:

            confidence = 0

        st.markdown("<br>", unsafe_allow_html=True)

        # =================================================
        # REAL RESULT
        # =================================================

        if str(prediction).upper() == "REAL":

            st.success(
                "🟢 This news is predicted as REAL."
            )

            st.metric(
                "🎯 Model Confidence",
                f"{confidence:.1f}%"
            )

            st.progress(
                min(int(confidence), 100)
            )

        # =================================================
        # FAKE RESULT
        # =================================================

        else:

            st.error(
                "🔴 This news is predicted as FAKE."
            )

            st.metric(
                "🎯 Model Confidence",
                f"{confidence:.1f}%"
            )

            st.progress(
                min(int(confidence), 100)
            )

# =========================================================
# DATASET PREVIEW
# =========================================================

st.markdown("---")

st.subheader("📚 Dataset Preview")

st.write(
    f"Dataset contains {total_news} news articles."
)

st.dataframe(
    df,
    use_container_width=True,
    height=300
)

# =========================================================
# PROJECT INFORMATION
# =========================================================

st.markdown("---")

info_col1, info_col2, info_col3 = st.columns(3)

with info_col1:

    st.info(
        "🧠 **Machine Learning**\n\n"
        "TF-IDF + Logistic Regression"
    )

with info_col2:

    st.info(
        "📝 **NLP**\n\n"
        "News text analysis"
    )

with info_col3:

    st.info(
        "💻 **Application**\n\n"
        "Python + Streamlit"
    )

# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">

📰 News Intelligence Dashboard

<br>

Python • NLP • Machine Learning • Streamlit

</div>
""", unsafe_allow_html=True)