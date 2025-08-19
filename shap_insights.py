import shap
import streamlit as st
import matplotlib.pyplot as plt
import plotly.express as px
import pandas as pd

def render_shap(shap_df,row):
    st.subheader("🎯 SHAP Feature Importance")
    st.markdown("This section shows model explanations for failure predictions.")

    shap_sub = shap_df.sort_values(
        'XFORM_SHAP_VALUE', key=abs, ascending=False
    )

    top_n = st.slider("Top SHAP Features", 5, 24, 10)
    shap_sub = shap_sub.head(top_n)

    # Convert SHAP to percentage
    shap_sub['SHAP_PCT'] = shap_sub['XFORM_SHAP_VALUE'] * 100

    # === SHAP bar chart in percentage ===
    fig3 = px.bar(
        shap_sub,
        x=shap_sub['SHAP_PCT'].round(2),
        y='FEATURE_NAME',
        orientation='h',
        title="Top SHAP Feature Contributions (%)",
        labels={"x": "SHAP Value (%)", "FEATURE_NAME": "Feature"}
    )
    st.plotly_chart(fig3, use_container_width=True)

    # === Feature values table ===
    st.markdown("### 📋 Feature Values Used for Prediction")
    st.markdown(f"**Planned Change Failure Probability:** `{row['NEW_CHANGE_PROB']:.2%}`")

    feature_table = pd.DataFrame({
        "Feature Name": shap_sub['FEATURE_NAME'],
        "Feature Value": shap_sub['CURRENT_VALUE_FORMATTED'],
        "SHAP Value (%)": shap_sub['SHAP_PCT'].round(2)
    })

    # Apply coloring: green for negative, red for positive
    def color_shap(val):
        color = 'red' if val > 0 else 'green'
        return f'background-color: {color}; color: white;'

    st.dataframe(
    feature_table,
    use_container_width=True
)

