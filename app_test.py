# === FILE STRUCTURE ===
# app.py (Main entry)
# ├── pages/
# │   ├── overview.py
# │   ├── detail_view.py
# │   ├── shap_insights.py
# │   └── ai_agent.py
# └── utils/
#     ├── loader.py
#     └── risk_utils.py

# === app.py ===
import streamlit as st
from utils.loader import load_data
from utils.risk_utils import risk_category
import pandas as pd

# PAGE SETUP
st.set_page_config(layout="wide", page_title="ITSM Change Risk Dashboard")
st.title("🔍 ITSM Change Risk Dashboard with AI Insights")

# LOAD DATA
main_df, shap_df, matched_df = load_data()

# FILTERS
st.sidebar.header("📊 Filter Changes")
min_date = main_df['PLANNED_START_DATE'].min()
max_date = main_df['PLANNED_START_DATE'].max()
selected_date = st.sidebar.date_input("Planned Change Date Range", [min_date, max_date])
thresh = st.sidebar.slider("Min Failure Probability", 0.0, 1.0, 0.05)

filtered_df = main_df[
    (main_df['PLANNED_START_DATE'] >= pd.to_datetime(selected_date[0])) &
    (main_df['PLANNED_START_DATE'] <= pd.to_datetime(selected_date[1])) &
    (main_df['NEW_CHANGE_PROB'] >= thresh)
].copy()
filtered_df['RISK_CATEGORY'] = filtered_df['NEW_CHANGE_PROB'].apply(risk_category)

selected_id = st.selectbox("Select Planned Change ID", filtered_df['NEW_CHANGE_ID'])

row = filtered_df[filtered_df['NEW_CHANGE_ID'] == selected_id].iloc[0]
details = matched_df[ matched_df['NEW_CHANGE_ID'] == selected_id]
shapley = shap_df[ shap_df['NEW_CHANGE_ID'] == selected_id]


matched_subset = matched_df[
    (matched_df['NEW_CHANGE_ID'] == 'CHG0812587') &
    (matched_df['CHANGE_SIMILARITY_SCORE'] >= 0.7) &
    (matched_df['MATCHED_CI_NAME'] == row['NEW_CHANGE_CI_NAME']) &
    (matched_df['MATCHED_CHANGE_HIERARCHY'] == row['NEW_CHANGE_HIERARCHY'])
]

# TAB NAVIGATION
tab1, tab2, tab3, tab4 = st.tabs(["📈 Overview", "🔎 Detail View", "🎯 SHAP Insights", "🤖 AI Agent"])

with tab1:
    from pages.overview import render_overview
    render_overview(filtered_df)

with tab2:
    from pages.detail_view import render_detail_view
    render_detail_view(filtered_df, matched_df)

with tab3:
    from pages.shap_insights import render_shap
    render_shap(filtered_df, shap_df)

with tab4:
    # === AI AGENT SECTION (embedded directly in app.py) ===
    import ollama
    import numpy as np
    import streamlit as st

    def generate_explanation_prompt(feature_data, shap_values_df, definitions, top_n=5):
        # Few-shot prefix
        few_shot_intro = """
        Example Explanations:

        Feature: change_lead_duration  
        Definition: Time between change creation and planned start.  
        Value: 2 days  
        SHAP contribution to risk: +0.0352  
        Explanation: A short lead time may indicate rushed planning, increasing the likelihood of oversight and failure.

        Feature: submitter_prior_changes  
        Definition: Number of past changes submitted by this person.  
        Value: 45  
        SHAP contribution to risk: -0.0181  
        Explanation: The submitter has significant prior experience, which likely contributes to a lower risk score.

        Feature: template_prior_changes  
        Definition: Number of prior changes using the same template.  
        Value: 0  
        SHAP contribution to risk: +0.0419  
        Explanation: Lack of historical use for this change template introduces uncertainty and risk.

        ---
        """
        
        sorted_df = shap_values_df.loc[shap_values_df['FEATURE_VALUE'].abs().sort_values(ascending=False).index].head(5)

        explanation_blocks = []
        for _, row in sorted_df.iterrows():
            feature = row['FEATURE_NAME']
            shap_val = row['XFORM_SHAP_VALUE']
            value = feature_data.get(feature, 'N/A')
            desc = definitions.get(feature, "No description available.")
            block = (
                f"Feature: {feature}\n"
                f"Definition: {desc}\n"
                f"Value: {value}\n"
                f"SHAP contribution to risk: {shap_val:.4f}\n"
            )
            explanation_blocks.append(block)

        extra_context = (
            "This change record is part of an IT Service Management system used to manage planned infrastructure, application, or network changes. "
            "The goal is to assess the risk of failure proactively so that the Change Advisory Board (CAB) can plan mitigation actions, seek approvals, or postpone risky changes. The planned changes are upcoming changes and the matches changes are all changes in the past that have caused a failure "
            "Based on this, write a , clear, business-friendly explanation** for why this change might succeed or fail. Avoid listing all features. Summarize risk factors and explain the overall risk level in plain language suitable for CAB decision-makers.Avoid technical jargon unless necessary. Be persuasive and insightful.\n\n"
        )

        return few_shot_intro + extra_context + (
            "You are a change risk analyst. Explain the impact of the following features "
            "on the predicted failure probability of an ITSM change in clear, simple terms:\n\n"
            + "\n---\n".join(explanation_blocks)
            + "\n\nProvide explanations suitable for a CAB approver who may not be technical."
        )
    
    # === AI Interaction UI ===
    st.subheader("🤖 AI Recommendation Agent")

    feature_columns = [
        col for col in shap_df.columns if col in [
            'FEATURE_NAME','FEATURE_VALUE'
        ]
    ]
    feature_data = shapley[feature_columns].to_dict()

    feature_definitions = {
        "lead_time": "Time taken from the planned start date to the actual start date of the change. Higher lead times could indicate a complex change.",
        "change_hierarchy_prior_failure_rate": "The prior failure rate for the change hierarchy in the last 180 days. High failure rates may indicate increased risk.",
        "ci_change_incident_rate": "Percentage of changes for the configuration item that have caused incidents.",
        "service_concat_change_incident_rate": "Percentage of changes for the Change Service + Sub Service that have caused incidents.",
        "cmdb_technology_ci_owner_approval_prior_failure_rate": "Percentage of change failures in the last 180 days for the CI Owner.",
        "opened_by_change_incident_rate": "Percentage of incidents compared to changes for the person who opened the change in the last 180 days.",
        "change_authorize_approval_prior_failure_rate": "Percentage of change failures in the last 180 days for the Change Authorizer.",
        "change_hierarchy_prior_changes": "Number of prior changes for the change hierarchy.",
        "implement_change_incident_rate_c": "Incident rate for the implementor: incidents divided by closed changes.",
        "change_reason_prior_failure_rate_c": "Failure rate in the last 180 days based on the Change Reason.",
        "change_implement_prior_failure_rate_c": "Failure rate in the last 180 days based on the Change Implementor.",
        "cmdb_impacted_business_prior_changes_c": "Failure rate in the last 180 days for the CIs impacted by the change.",
        "service_concat_prior_failure_rate_c": "Failure rate in the last 180 days for the Change Service+Sub_service.",
        "affected_cis_count": "Number of Configuration Items impacted by the change.",
        "change_actual_assesser_prior_failure_rate_c": "Failure rate in the last 180 days for the Actual Assessor.",
        "change_hierarchy_prior_failure_rate_c": "Failure rate in the last 180 days for the Change Hierarchy ID combination.",
        "opened_by_change_incident_rate_c": "Incident rate for the individual who opened the change: incidents divided by closed changes.",
        "support_group_days_since_first_closed_change_c": "Number of days since the first closed change by the support group.",
        "opened_by_prior_changes_c": "Number of prior changes closed by the individual who opened this change.",
        "service_concat_days_since_latest_change_incident_c": "Number of days since the last incident for the change service + sub_service."
    }

    prompt = generate_explanation_prompt(feature_data, shapley, feature_definitions)
    
    if st.button("Explain via llama3"):
        with st.spinner("Contacting llama3 agent..."):
            response = ollama.chat(
                model="llama3",
                messages=[{"role": "user", "content": prompt}]
            )
        st.markdown("### 🧠 Explanation")
        st.write(response["message"]["content"])
