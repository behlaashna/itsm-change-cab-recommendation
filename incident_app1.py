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
from ingest_historical_incident import ingest_csv_files
from rag_engine import RagEngine
from utils.loader import load_data
from utils.risk_utils import risk_category
import pandas as pd
import ollama
import numpy as np
import sys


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
    (matched_df['NEW_CHANGE_ID'] == selected_id)
]

sorted_df = shapley.loc[shapley['FEATURE_VALUE'].abs().sort_values(ascending=False).index]
feature_columns = [
            col for col in shapley.columns if col in [
            'FEATURE_NAME','FEATURE_VALUE'
        ]
]
feature_data = shapley[feature_columns].to_dict()

feature_definitions = {
        "lead_time": "Time taken from the planned start date to the actual start date of the change. It is in seconds. You can covert it to days by dividing by 86400. Higher lead times could indicate a complex change.",
        "planned_duration": "Planned duration of the change implementation. It is in seconds. You can covert it to days by dividing by 86400.",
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


def get_formatted_shapley_text(sorted_df, feature_data, feature_definitions):
    """
    Extracts the top N features with SHAP values, their values, and descriptions,
    and returns a formatted string summary.

    Args:
        sorted_df (pd.DataFrame): DataFrame with 'FEATURE_NAME' and 'XFORM_SHAP_VALUE'
        feature_data (dict): Feature values for a single change {feature: value}
        feature_definitions (dict): Mapping from feature name to description
        top_n (int): Number of top features to include (default = 10)

    Returns:
        str: Formatted SHAP summary
    """
    top_features = []

    for _, row in sorted_df.iterrows():
        feature = row['FEATURE_NAME']
        shap_val = row['XFORM_SHAP_VALUE']
        value = row['FEATURE_VALUE']
        desc = feature_definitions.get(feature, "No description available.")
        top_features.append((feature, value, shap_val, desc))

    formatted_shapley_text = "\n".join([
        f"- {feature}: {value} (SHAP: {shap_val:.3f}) — {desc}"
        for feature, value, shap_val, desc in top_features
    ])

    return formatted_shapley_text
    
formatted_shapley_text = get_formatted_shapley_text(
    sorted_df=sorted_df,
    feature_data=row.to_dict(),
    feature_definitions=feature_definitions
    )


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
    render_shap(shapley,row)

with tab4:
    # === AI AGENT SECTION (embedded directly in app.py) ===
    
    # --- RAG Engine Integration ---
    # Initialize the RAG engine and retrieve documents
    rag_context = ""
    rag_query = ""
    try:
        # Check if there are any matched details before proceeding
        if not details.empty:
            engine = RagEngine(collection_name="historical_incident_records")
            # Select the first row of the details DataFrame for the query
            first_match = details.iloc[0]
            rag_query = (
                f"this is new query {row['NEW_CHANGE_DESCRIPTION']} "
                f"{row['NEW_CHANGE_CI_NAME']} {row['NEW_CHANGE_HIERARCHY']} "
            )
            # The ingestion should be done offline by running the ingest_historical_incident.py script.
            # The Streamlit app should only query the existing database.
            # print("about to ingest the csv files")
            # merged_df = ingest_csv_files(
            #     engine,
            #     ["changes_caused_incidents.csv"]
            # )
            retrieved_docs = engine.retrieve_documents(rag_query, top_k=3)
            print(f"Retrieved {len(retrieved_docs)} documents from RAG Engine.")

            # Format the retrieved documents for the prompt
            retrieved_docs_content = []
            for doc in retrieved_docs:
                print(f"Retrieved Doc ID: {doc['doc_id'].split('_')[0]}, Similarity: {doc['similarity']:.4f}")
                retrieved_docs_content.append(f"Retrieved Change ID: {doc['doc_id'].split('_')[0]} (Similarity: {doc['similarity']:.2f})\nContent: {doc['content']}")
            
            rag_context = "\n\n---\n\n**Context from RAG Engine (Similar Historical Changes):**\n" + "\n\n".join(retrieved_docs_content)
        else:
            rag_context = "\n\n---\n\n**No matched incident details found to build RAG query.**"

    except Exception as e:
        rag_context = f"\n\n---\n\n**Could not retrieve RAG context:** {e}"
    # --- End RAG Engine Integration ---

    # Generate point-wise technical recommendation using Mistral (or other Ollama model)
    mistral_prompt = f"""
    You are an ITSM change advisory assistant. A new change request has been submitted with the following details:

    Planned Start: {row['PLANNED_START_DATE'].date()}
    Planned End: {row['PLANNED_END_DATE'].date()}
    CI Name: {row['NEW_CHANGE_CI_NAME']}
    Change Hierarchy: {row['NEW_CHANGE_HIERARCHY']}
    Predicted Failure Probability: {row['NEW_CHANGE_PROB']:.2%}

    The following past changes are highly similar based on the description and have caused incidents. Analyze and provide recommendations.

    ---
    
    Matched Change: {details['MATCHED_CHANGE_ID']}
    Matched Incident: {details['MATCHED_INCIDENT_NUMBER']}
    Matched CI Name: {details['MATCHED_CI_NAME']}
    Matched Change Hierarchy: {details['MATCHED_CHANGE_HIERARCHY']}
    Incident Description:
    {details['MATCHED_INCIDENT_DESCRIPTION']}
    Does the CI name or hierarchy match? {'Yes' if row['NEW_CHANGE_CI_NAME'] in details['MATCHED_CI_NAME'].values or row['NEW_CHANGE_HIERARCHY'] in details['MATCHED_CHANGE_HIERARCHY'].values else 'No'}

    SHAP Key Contributors for the planned Change:
    
    {formatted_shapley_text}  # This should already be point-wise text from top SHAP values.

    ---

    Based on this, give business relevant and somewhat technical recommendations for the change implemention. Use the incident description to suggest what can be done differently to avoid an incident.
    Use the important shapley values them to give a risk summary and highly influencing factors.
    Include things to validate, avoid, or investigate before implementation. Be specific. 
    Also reference the matched incident number and change number in your advice.
    """

    # --- New RAG-Only Prompt ---
    rag_only_prompt = f"""
    You are an ITSM change advisory assistant. A new change request has been submitted with the following details:

    Planned Start: {row['PLANNED_START_DATE'].date()}
    Planned End: {row['PLANNED_END_DATE'].date()}
    CI Name: {row['NEW_CHANGE_CI_NAME']}
    Change Hierarchy: {row['NEW_CHANGE_HIERARCHY']}

    Based *only* on the following similar historical changes retrieved from our knowledge base, provide a summary of potential risks and recommendations.

    {rag_context}
    ---

    Your task is to analyze the provided historical context and suggest what can be to avoid past issues. Reference the retrieved change IDs in your advice.
    """

    # Display the two separate prompts in the UI
    with st.expander("Query Sent to RAG Engine"):
        st.text(rag_query)

    with st.expander("Final Prompt for Mistral (without RAG context)"):
        st.text(mistral_prompt)


        # Track AI run states
    if "run_ai" not in st.session_state:
        st.session_state.run_ai = False
    if "rerun_ai" not in st.session_state:
        st.session_state.rerun_ai = False
    if "run_rag_only_ai" not in st.session_state:
        st.session_state.run_rag_only_ai = False

    # Create columns for the buttons
    col1, col2 = st.columns(2)

    # Run AI recommendation only when the button is clicked
    with col1:
        if st.button("Explain via Mistral (Full Context,Without RAG)"):
            st.session_state.run_ai = True
            st.session_state.run_rag_only_ai = False  # Ensure other run is false
            st.session_state.rerun_ai = False

    with col2:
        if st.button("Explain with  RAG"):
            st.session_state.run_rag_only_ai = True
            st.session_state.run_ai = False # Ensure other run is false
            st.session_state.rerun_ai = False


    if st.session_state.run_ai:
        with st.spinner("Contacting mistral agent with full context(Without RAG)..."):
            response = ollama.chat(
                model="mistral",
                messages=[{"role": "user", "content": mistral_prompt}]
            )
        st.markdown("### 🧠 Full Context Explanation")
        st.write(response["message"]["content"])

        st.markdown("### ✍️ Feedback on AI Recommendation")
        user_feedback = st.text_area(
            "What did the AI miss? What else should it consider?",
            key="feedback_box"
        )

        if st.button("Submit Feedback and Re-run"):
            st.session_state.rerun_ai = True

    # --- New logic for RAG-only explanation ---
    if st.session_state.run_rag_only_ai:
        with st.spinner("Contacting mistral agent with RAG context..."):
            response = ollama.chat(
                model="mistral",
                messages=[{"role": "user", "content": rag_only_prompt}]
            )
        st.markdown("### 🧠 RAG-Only Explanation")
        st.write(response["message"]["content"])
        


    # Handle AI re-recommendation with feedback
    if st.session_state.rerun_ai:
        feedback_prompt = (
            mistral_prompt + f"\n\nUser Feedback on Previous Recommendation:\n{user_feedback}\n\n"
            "Please revise your recommendation accordingly, considering the user's comments and the previous explanation."
        )
        with st.spinner("Revising explanation with feedback..."):
            revised_response = ollama.chat(
                model="mistral",
                messages=[{"role": "user", "content": feedback_prompt}]
            )
        st.markdown("### 🔁 Revised AI Explanation")
        st.write(revised_response["message"]["content"])

        with open("feedback_log.txt", "a") as f:
            f.write(f"Change ID: {row['NEW_CHANGE_ID']}\nFeedback: {user_feedback}\n\n")
