import streamlit as st
from treasury import render_treasury
st.set_page_config(page_title="Treasury portfolio monitor | David Ndungu",layout="wide")
st.markdown("""<style>.block-container{max-width:1250px;padding-top:3rem;}[data-testid="stMetric"]{border:1px solid rgba(120,145,166,.26);border-radius:8px;padding:14px 16px;}[data-testid="stMetricValue"]{font-size:1.65rem;}</style>""",unsafe_allow_html=True)
render_treasury()
