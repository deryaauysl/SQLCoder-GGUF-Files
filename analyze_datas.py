
import json
import pandas as pd
import matplotlib.pyplot as plt

csv_file = 'C:\\sqlcoder_env\\sqlcoder_gguf\\sql-eval\\data\\questions_gen_postgres.csv'
md_json = 'C:\\sqlcoder_env\\sqlcoder_gguf\\project\\defog-data\\yelp\\yelp.json'
json_file = 'C:\\sqlcoder_env\\sqlcoder_gguf\\project\\questions_gen_yelp_wm.json'

def analyze_data(csv_file):
    # Read the CSV file
    df = pd.read_csv(csv_file)

    # Read inside things in metadata
    with open(md_json, 'r') as f:
        metadata = json.load(f)

    # Filter all lines with db_name as "unique db_name"
    db_name_data = df[df['db_name'] == "yelp"]


    if len(db_name_data) == 0:
        print("No data found for db_name = 'yelp'")
        return df
    
    # Convert all db_name data to list of dictionaries
    db_name_records = []
    for index, row in db_name_data.iterrows():
        record = {
            "db_name": row['db_name'],
            "query": row['query'],
            "question": row['question'],
            "instructions": row['instructions'],
            #"full_instructions": row['full_instructions'],
            "metadata": {
                "source": metadata
            }
        }
        db_name_records.append(record)
    
    # Save all db_name data to JSON file
    json_file = 'C:\\sqlcoder_env\\sqlcoder_gguf\\project\\questions_gen_yelp_wm.json'
    with open(json_file, 'w') as f:
        json.dump(db_name_records, f, indent=4)
    
    print(f"\n RESULTS ")
    print(f"Saved {len(db_name_records)} these records to: {json_file}")
    
    
    return df, db_name_data, db_name_records

if __name__ == "__main__":
    try:
        df, db_name_data, db_name_records = analyze_data(csv_file)
        print(f"\nTotal db_name questions extracted: {len(db_name_records)}")
    except Exception as e:
        print("Error occurred:", e)
        import traceback
        traceback.print_exc()