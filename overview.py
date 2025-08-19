import streamlit as st
import altair as alt
import plotly.express as px

def render_overview(df):
    st.subheader("⚠️ High-Risk Changes")
    st.dataframe(df[['NEW_CHANGE_ID', 'PLANNED_START_DATE', 'NEW_CHANGE_PROB', 'RISK_CATEGORY']])

    col1, col2, col3 = st.columns(3)
    col1.metric("Filtered Changes", len(df))
    col2.metric("Avg. Failure Risk", f"{df['NEW_CHANGE_PROB'].mean():.2%}")
    col3.metric("Max Risk", f"{df['NEW_CHANGE_PROB'].max():.2%}")

    st.subheader("📅 Change Volume Over Time")
    vol_df = df.groupby(df['PLANNED_START_DATE'].dt.to_period('M').dt.to_timestamp()).agg(
        change_count=('NEW_CHANGE_ID', 'count'),
        avg_risk=('NEW_CHANGE_PROB', 'mean')
    ).reset_index()

    line = alt.Chart(vol_df).mark_line(point=True).encode(
        x='PLANNED_START_DATE:T',
        y='change_count:Q',
        tooltip=['PLANNED_START_DATE', 'change_count', 'avg_risk']
    ).properties(height=300)
    st.altair_chart(line, use_container_width=True)

    st.subheader("📊 Risk Category Distribution")
    pie = px.pie(df, names='RISK_CATEGORY', title='Risk Category Breakdown', hole=0.4)
    st.plotly_chart(pie, use_container_width=True)

    st.subheader("📉 Risk Probability Histogram")
    hist = px.histogram(df, x="NEW_CHANGE_PROB", nbins=20)
    st.plotly_chart(hist, use_container_width=True)
