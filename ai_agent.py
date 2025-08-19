import streamlit as st

# === AI AGENT ===
st.subheader("🤖 AI Recommendation Agent")

# Build the prompt
prompt = f"""
You are a CAB (Change Advisory Board) approver. Your task is to evaluate the risk of an IT change, using historical change data to guide your assessment and decision-making.

Change Information:

Historical Context (Please focus heavily on these details):
Use the following matched historical change data to guide your analysis. Your answers should rely primarily on this historical data to assess the risk, determine approval/rejection, and recommend mitigations. All the probabilities are shared in decimal values, convert them to percentage and show in your recommendation. Show the time zone when sharing planned hour of day.

Required Analysis:

Risk Summary:
Given the failure probability, implementation, and backout plans of the new change, analyze the historical data. How do the matched changes for this particular change inform the risk level? 

What patterns or trends in the past indicate higher or lower risk for this change? 

Approval Decision:
Should this change be approved or rejected?

Compare the new change’s plans and timing with its matched historical changes.

Compare the new change’s failure probability with its matched historical changes failure probability and actual outcomes.

What are the most significant differences or similarities?

Based on these insights, make a decision and justify it thoroughly.

Recommendations:

Implementation and Backout Plans:
How do the new plans compare with matched historical changes for this change ? Are there specific elements from the matched changes for this change that suggest adjustments or improvements for this change’s plans?

Timing:
Does the new change’s planned start hour and weekday align with the successful (or unsuccessful) timing of matched changes for this change? What lessons from historical timing can be applied here to mitigate risk?

Close Notes Insights:
Review the close notes of matched changes. Did any historical changes matched for this change encounter similar challenges? What recommendations can you extract from the close notes that could be applied to the new change to improve its likelihood of success?"""

# === LLAMA LOCAL AGENT ===
def query_llama(prompt):
    result = subprocess.run(["ollama", "run", "mistral"], input=prompt.encode(), capture_output=True)
    return result.stdout.decode()

use_ollama = st.toggle("Use Ollama locally")
if st.button("💬 Get Recommendation"):
    with st.spinner("Thinking..."):
        response = query_llama(prompt)
        st.markdown("### 📝 Recommendation")
        st.markdown(response)
        
        
if st.button("👍 This was helpful"):
    st.success("Thanks for the feedback!")

if st.button("👎 Needs improvement"):
    st.info("Feedback noted. We'll improve the recommendation logic.")

