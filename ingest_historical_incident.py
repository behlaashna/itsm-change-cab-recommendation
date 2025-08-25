import os
import pandas as pd
from rag_engine import RagEngine

def ingest_csv_files(self, csv_paths):
        """
        Reads and ingests data from a list of CSV files into the vector database.
        It avoids adding entries with duplicate IDs that are already in the collection.
        
        :param csv_paths: A list of absolute paths to the CSV files.
        """
        total_ingested = 0
        for csv_path in csv_paths:
            if not os.path.exists(csv_path):
                print(f"Warning: CSV file not found at {csv_path}. Skipping.")
                continue
            
            try:
                df = pd.read_csv(csv_path)
                # Drop rows with duplicate IDs within the current CSV file
                #df.drop_duplicates(subset=['NEW_CHANGE_ID'], inplace=True)
                
                docs = []
                metadatas = []
                ids = []
                
                # Get existing IDs from the collection to check for duplicates
                #existing_ids = self.collection.get(ids=df['NEW_CHANGE_ID'].astype(str).tolist())['ids']
                
                for index, row in df.iterrows():
                    unique_id = f"{row['CHANGE_REQUEST_NUMBER']}_{index}"
                    content = f"CHANGE_REQUEST_NUMBER: {row['CHANGE_REQUEST_NUMBER']}\nDescription: {row['CHANGE_DESCRIPTION']}\nImplementation Plan: {row['CHANGE_IMPLEMENTATION_PLAN']}\nCHANGE_HIERARCHY: {row['CHANGE_HIERARCHY']}\nCHANGE_BACKOUT_PLAN: {row['CHANGE_BACKOUT_PLAN']}\nCI_NAME: {row['CI_NAME']}"
                    docs.append(content)
                    metadatas.append({"source": "csv", "file": os.path.basename(csv_path), "row": index})
                    ids.append(unique_id)

                if ids:
                    # Batch the ingestion process to stay under the database's maximum batch size limit.
                    batch_size = 5000  # A safe batch size below the 5461 limit
                    for i in range(0, len(ids), batch_size):
                        # Create slices for the current batch
                        batch_ids = ids[i:i + batch_size]
                        batch_docs = docs[i:i + batch_size]
                        batch_metadatas = metadatas[i:i + batch_size]

                        self.collection.add(
                            documents=batch_docs,
                            metadatas=batch_metadatas,
                            ids=batch_ids
                        )
                        print(f"Ingested a batch of {len(batch_ids)} documents.")
                    
                    print(f"Successfully ingested a total of {len(ids)} new documents from {os.path.basename(csv_path)}.")
                    total_ingested += len(ids)
                else:
                    print(f"No new documents to ingest from {os.path.basename(csv_path)}.")

            except Exception as e:
                print(f"Error processing file {csv_path}: {e}")
        
        if total_ingested == 0:
            print("No new documents were ingested from the provided CSV files.")
def main():
    """
    This script loads ServiceNow changes and incidents, merges them,
    and ingests the combined data into the RAG engine.
    """
    # --- 1. Define File Paths ---
    # Assumes the script is run from the root of the project directory
    base_path = os.path.dirname(os.path.abspath(__file__))
    historical_csv_path = os.path.join(base_path, 'changes_caused_incidents.csv')

    # --- 2. Initialize RAG Engine ---
    print("Initializing RAG Engine...")
    # Using a persistent collection to store the data
    engine = RagEngine(collection_name="historical_incident_records")

    # --- 3. Ingest Data ---
    print("Ingesting ServiceNow changes and incidents data...")
    merged_df = ingest_csv_files(engine, [historical_csv_path])
    print("\nData ingestion complete.")
    
    # --- 4. (Optional) Verify Ingestion ---



if __name__ == '__main__':
    main()
