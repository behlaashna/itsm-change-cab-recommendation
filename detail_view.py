import streamlit as st

def render_detail_view(row, details):
    st.subheader("🔎 Analyze a Specific Change")

    # Add a sort flag: 2 for both matches, 1 for either matches, 0 for none
    details = details.copy()
    details['match_score'] = (
        (details['MATCHED_CI_NAME'] == row['NEW_CHANGE_CI_NAME']).astype(int) +
        (details['MATCHED_CHANGE_HIERARCHY'] == row['NEW_CHANGE_HIERARCHY']).astype(int)
    )

    # Sort: highest match_score first, then by similarity score if you have one
    if 'SIMILARITY_SCORE' in details.columns:
        details = details.sort_values(by=['match_score', 'SIMILARITY_SCORE'], ascending=[False, False])
    else:
        details = details.sort_values(by=['match_score'], ascending=False)

    # Keep only top 5
    top_details = details.head(5)

    # Display planned change info
    st.markdown(f"**Planned Start:** {row['PLANNED_START_DATE'].date()}")
    st.markdown(f"**Planned End:** {row['PLANNED_END_DATE'].date()}")
    st.markdown(f"**Planned Change Failure Probability:** `{row['NEW_CHANGE_PROB']:.2%}`")
    st.markdown(f"**Planned Change CI Name:** `{row['NEW_CHANGE_CI_NAME']}`")
    st.markdown(f"**Planned Change Hierarchy:** `{row['NEW_CHANGE_HIERARCHY']}`")

    st.markdown("### 🏆 Top 5 Matched Changes")
    for _, match in top_details.iterrows():
        st.markdown(f"""
        **Matched Change Number:** `{match['MATCHED_CHANGE_ID']}`  
        **Matched CI Name:** `{match['MATCHED_CI_NAME']}`  
        **Matched Change Hierarchy:** `{match['MATCHED_CHANGE_HIERARCHY']}`  
        **Matched Incident Number:** `{match['MATCHED_INCIDENT_NUMBER']}`  
        **Similarity Score:** `{match['CHANGE_SIMILARITY_SCORE']}`  
        **Match Strength:** `{"Strong" if match['match_score'] == 2 else "CI/Hierarchy Match" if match['match_score'] == 1 else "CI/Hierachy Not Matched"}`
        """)
