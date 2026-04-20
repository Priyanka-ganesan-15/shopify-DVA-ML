import streamlit as st

from src.config import APP_TITLE

st.set_page_config(page_title=APP_TITLE, page_icon="bar_chart", layout="wide")

st.markdown(
    """
    <style>
    .hero {
        padding: 1.25rem 1.5rem;
        border-radius: 16px;
        background: linear-gradient(120deg, #f1dca7 0%, #d9ead3 55%, #bfd7ea 100%);
        border: 1px solid #d5c28f;
    }
    .hero h1 { margin: 0; font-size: 2rem; }
    .hero p { margin: 0.4rem 0 0 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>Shopify Ecommerce Intelligence Studio</h1>
      <p>Use the left navigation to explore comprehensive EDA, interactive visual analytics, and predictive experiments.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(
    "Open the pages in the sidebar: Introduction, Understand the Data, Predictions Forecasts Models, Real World ML Strategy, and Test and Results."
)

st.markdown("### Demo Flow")
st.markdown("1. Start with **Introduction** for business KPIs and narrative framing.")
st.markdown("2. Go to **Understand the Data** for deep exploratory analysis and drilldowns.")
st.markdown("3. Use **Predictions Forecasts Models** to run ML models, forecasts, and what-if experiments.")
st.markdown("4. Finish in **Real World ML Strategy** for implementation roadmap, risk controls, and program documentation.")
st.markdown("5. Run **Test and Results** to benchmark models and generate documented outcomes.")
