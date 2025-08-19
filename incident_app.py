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


details = matched_df[
    (matched_df['NEW_CHANGE_ID'] == selected_id) &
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
    render_detail_view(row, details)

with tab3:
    from pages.shap_insights import render_shap
    render_shap(filtered_df, shap_df)

with tab4:
    # === AI AGENT SECTION (embedded directly in app.py) ===
    import ollama
    import numpy as np
    import streamlit as st

    def generate_explanation_prompt(feature_data, shap_values_df, definitions, matched_incident_descriptions, matched_ci_name, matched_change_hierarchy, current_ci_name, current_change_hierarchy, top_n=20):
        # Few-shot prefix
        few_shot_intro = """
        Example Explanations:

        A change with a very short lead time may indicate rushed planning, increasing the likelihood of oversight and failure.

        If the submitter has significant prior experience, it typically contributes to lower risk.

        A change using a template with no historical precedent introduces uncertainty and risk.

        ---
        """

        sorted_df = shapley.loc[shapley['FEATURE_VALUE'].abs().sort_values(ascending=False).index]

        top_features = []
        for _, row in sorted_df.iterrows():
            feature = row['FEATURE_NAME']
            shap_val = row['XFORM_SHAP_VALUE']
            value = row['FEATURE_VALUE']
            desc = feature_definitions.get(feature, "No description available.")
            top_features.append((feature, value, shap_val, desc))

        matched_context = "\n\nPast matched changes that caused incidents had the following characteristics:"
        for desc in matched_incident_descriptions:
            matched_context += f"\n- Incident Insight: {desc.strip()}"

        hierarchy_match = "Yes" if matched_change_hierarchy == current_change_hierarchy else "No"
        ci_name_match = "Yes" if matched_ci_name == current_ci_name else "No"

        extra_context = (
        "This change record is part of an IT Service Management system used to manage planned infrastructure, application, or network changes. Dont use the exact words in the recommendation"
        "The goal is to assess the risk of failure proactively so that the Change Advisory Board (CAB) can plan mitigation actions, seek approvals, or postpone risky changes. "
        "The planned changes are upcoming changes and the matched changes are all past changes that have caused a failure. "
        f"\n\nMatch on CI Name: {ci_name_match} | Match on Change Hierarchy: {hierarchy_match}. "
        "Below are business-relevant recommendations derived from both past incident patterns and SHAP model insights."
        )

        return few_shot_intro + extra_context + matched_context + "\n\nTop Influential Factors:\n" + "\n".join(
        [f"- {desc} (Value: {val})" for feat, val, shap, desc in top_features]
            ) + "\n\nProvide a coherent and concise summary, not a list, interpreting how these factors, matched incidents, and hierarchy/CI similarities may impact the success or failure of the change. Be business-relevant and advisory."


    # === AI Interaction UI ===
    with st.container():
        st.subheader("🤖 AI Recommendation Agent")

        feature_columns = [
            col for col in shap_df.columns if col in [
            'FEATURE_NAME','FEATURE_VALUE'
        ]
    ]
    feature_data = shapley[feature_columns].to_dict()

    feature_definitions = {
        "lead_time": "Time taken from the planned start date to the actual start date of the change. Higher lead times could indicate a complex change.",
        "planned_duration": "Planned duration of the change implementation.",
        "implement_days_since_first_closed_change_c": "Days since the implementor's first closed change.",
        "ci_days_since_first_closed_change_c": "Days since the CI's first closed change.",
        "service_concat_prior_changes_c": "Number of prior changes for the Change Service + Sub Service.",
        "change_hierarchy_prior_changes_c": "Number of prior changes for the change hierarchy.",
        "implement_change_velocity_in_months_c": "Average number of months between implementor's changes.",
        "service_concat_change_velocity_in_months_c": "Average number of months between changes in the Change Service + Sub Service.",
        "authorizer_prior_changes_c": "Number of prior changes authorized by the same person.",
        "cmdb_application_support_group_prior_failure_rate_c": "Failure rate for the application support group over the last 180 days.",
        "cmdb_supported_by_prior_failure_rate_c": "Failure rate for the supporting CI over the last 180 days.",
        "cmdb_supported_by_prior_changes_c": "Number of prior changes for the supporting CI.",
        "cmdb_support_group_prior_failure_rate_c": "Failure rate of the support group over the last 180 days.",
        "affected_cis_count": "Number of Configuration Items impacted by the change.",
        "implement_change_failure_incident_days_ratio_c": "Ratio of days with incidents after changes by implementor.",
        "planner_prior_failure_rate_c": "Failure rate for the planner over the last 180 days.",
        "ci_change_incident_rate_c": "Percentage of changes for the CI that caused incidents.",
        "change_hierarchy_prior_failure_rate_c": "Failure rate for the Change Hierarchy ID combination.",
        "change_authorize_approval_prior_failure_rate_c": "Failure rate for the Change Authorizer.",
        "cmdb_technology_ci_owner_approval_prior_failure_rate_c": "Failure rate for the CI Owner over the last 180 days.",
        "change_reason_prior_failure_rate_c": "Failure rate in the last 180 days based on the Change Reason.",
        "service_concat_change_incident_rate_c": "Incident rate for Change Service + Sub Service.",
        "implement_change_incident_rate_c": "Incident rate for the implementor: incidents divided by closed changes.",
        "opened_by_change_incident_rate_c": "Incident rate for the person who opened the change.",
    }

    matched_incident_descriptions = details['MATCHED_INCIDENT_DESCRIPTION'].tolist()
    matched_ci_name = details['MATCHED_CI_NAME'].iloc[0]
    matched_change_hierarchy = details['MATCHED_CHANGE_HIERARCHY'].iloc[0]
    current_ci_name = row['NEW_CHANGE_CI_NAME']
    current_change_hierarchy = row['NEW_CHANGE_HIERARCHY']

    prompt = generate_explanation_prompt(
        feature_data,
        shapley,
        feature_definitions,
        matched_incident_descriptions,
        matched_ci_name,
        matched_change_hierarchy,
        current_ci_name,
        current_change_hierarchy
    )

    if st.button("Explain via mistral"):
        with st.spinner("Contacting mistral agent..."):
            response = ollama.chat(
                model="mistral",
                messages=[{"role": "user", "content": prompt}]
            )
        st.markdown("### 🧠 Explanation")
        st.write(response["message"]["content"])

        st.markdown("### ✍️ Feedback on AI Recommendation")
        user_feedback = st.text_area("What did the AI miss? What else should it consider?", key="feedback_box")

        if st.button("Submit Feedback and Re-run"):
            feedback_prompt = prompt + f"\n\nUser Feedback on Previous Recommendation:\n{user_feedback}\n\nPlease revise your recommendation accordingly, considering the user's comments and the previous explanation."
            with st.spinner("Revising explanation with feedback..."):
                revised_response = ollama.chat(
                    model="llama3",
                    messages=[{"role": "user", "content": feedback_prompt}]
                )
            st.markdown("### 🔁 Revised AI Explanation")
            st.write(revised_response["message"]["content"])

            with open("feedback_log.txt", "a") as f:
                f.write(f"Change ID: {current_change['CHANGE_ID']}\nFeedback: {user_feedback}\n\n")


