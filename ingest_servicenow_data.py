import os
import pandas as pd
from rag_engine import RagEngine

def ingest_servicenow_changes_and_incidents(engine, changes_csv_path, incidents_csv_path):
    """
    Loads ServiceNow changes and incidents, merges them, and ingests the combined data into the provided RAG engine.
    Args:
        engine: An instance of RagEngine.
        changes_csv_path: Path to the changes CSV file.
        incidents_csv_path: Path to the incidents CSV file.
    """
    # --- 1. Load Data ---
    changes_df = pd.read_csv(changes_csv_path)
    incidents_df = pd.read_csv(incidents_csv_path)

    # --- 2. Merge DataFrames ---
    merged_df = pd.merge(
        changes_df,
        incidents_df,
        left_on='Change Number',
        right_on='Related Change',
        how='left'
    )
    merged_df['incident number'] = merged_df['incident number'].fillna('N/A')
    merged_df['short description'] = merged_df['short description'].fillna('No related incident')

    # --- 3. Define Data Mapping and Ingest ---
    text_columns_map = {
        "Change Description": "Description",
        "Change Type": "Change Type",
        "Priority": "priority",
        "State": "state",
        "CAB Approval Comments": "CAB Approval Comments",
        "Related Incident Number": "incident number",
        "Incident Description": "short description"
    }
    engine.ingest_dataframe(
        df=merged_df,
        id_column='Change Number',
        text_columns_map=text_columns_map
    )
    return merged_df

def main():
    """
    This script loads ServiceNow changes and incidents, merges them,
    and ingests the combined data into the RAG engine.
    """
    # --- 1. Define File Paths ---
    # Assumes the script is run from the root of the project directory
    base_path = os.path.dirname(os.path.abspath(__file__))
    changes_csv_path = os.path.join(base_path, 'servicenow_changes.csv')
    incidents_csv_path = os.path.join(base_path, 'servicenow_incidents.csv')

    # --- 2. Initialize RAG Engine ---
    print("Initializing RAG Engine...")
    # Using a persistent collection to store the data
    engine = RagEngine(collection_name="servicenow_knowledge_base")

    # --- 3. Ingest Data ---
    print("Ingesting ServiceNow changes and incidents data...")
    merged_df = ingest_servicenow_changes_and_incidents(engine, changes_csv_path, incidents_csv_path)
    print("\nData ingestion complete.")
    
    # --- 4. (Optional) Verify Ingestion ---
    print("\n--- Verifying ingestion by retrieving a sample document ---")
    if not merged_df.empty:
        sample_change_number = merged_df['Change Number'].iloc[0]
        retrieved_docs = engine.retrieve_documents(query=f"Tell me about {sample_change_number}", top_k=1)
        for doc in retrieved_docs:
            print(f"ID: {doc['doc_id']}")
            print(f"Similarity: {doc['similarity']:.4f}")
            print("--- Content ---")
            print(doc['content'])
            print("---------------")
    else:
        print("Merged DataFrame is empty, skipping verification.")


if __name__ == '__main__':
    main()
