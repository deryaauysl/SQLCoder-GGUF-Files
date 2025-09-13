# duzgun calismiyor, deneme amacli yazildi, eksik ve hatali olabilir

import argparse
import json
import pandas as pd
import os
from llama_cpp import Llama

def load_schema(db_name):
    """Load database schema from SQL file"""
    schema_file = f"defog-data/{db_name}/{db_name}.sql"
    
    if os.path.exists(schema_file):
        with open(schema_file, 'r') as f:
            schema_content = f.read()
        return schema_content[:500]  # Limit schema size
    else:
        print(f"Schema file not found: {schema_file}")
        return ""

def create_enhanced_prompt(row, schema):
    """Create prompt with schema information"""
    question = row.get('question', '')
    db_name = row.get('db_name', '')
    
    # Keep prompt short and simple
    enhanced_prompt = f"""Database: {db_name}

Tables:
{schema}

Question: {question}

SQL:"""
    
    return enhanced_prompt

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-q", "--questions_file", type=str, required=True)
    parser.add_argument("-m", "--model", type=str, required=True)
    parser.add_argument("-f", "--prompt_file", type=str, required=True)
    parser.add_argument("-o", "--output_file", type=str, required=True)
    parser.add_argument("-n", "--num_questions", type=int, default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    
    # Load model with minimal settings
    print("Loading model...")
    try:
        llm = Llama(
            model_path=args.model, 
            n_ctx=512,  # Very small context - same as your working test
            n_threads=2,
            verbose=False,
            use_mmap=True,
            use_mlock=False
        )
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Failed to load model: {e}")
        return
    
    # Load questions
    df = pd.read_csv(args.questions_file)
    if args.num_questions:
        df = df.head(args.num_questions)
    
    results = []
    
    # Process each question
    for idx, row in df.iterrows():
        db_name = row.get('db_name', '')
        question = row.get('question', '')
        
        # Load schema for this database
        schema = load_schema(db_name)
        
        # Create simple prompt with schema
        if schema:
            prompt = create_enhanced_prompt(row, schema)
        else:
            prompt = f"Question: {question}\nSQL:"
        
        # Keep prompt short to fit in 512 context
        if len(prompt) > 300:
            prompt = prompt[:300] + "\nSQL:"
        
        try:
            output = llm(prompt, max_tokens=100, temperature=0.1)
            generated_sql = output['choices'][0]['text'].strip()
            
            # Clean up the generated SQL
            if "SQL:" in generated_sql:
                generated_sql = generated_sql.split("SQL:")[-1].strip()
            
            status = 'success'
        except Exception as e:
            generated_sql = ''
            status = f'error: {str(e)}'
        
        results.append({
            'question': question,
            'db_name': db_name,
            'generated_sql': generated_sql,
            'ground_truth': row.get('query', ''),
            'status': status
        })
        
        if args.verbose:
            print(f"Done: {idx + 1}/{len(df)}")
            print(f"Generated: {generated_sql[:80]}...")
    
    # Save results
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    
    print(f"Saved {len(results)} results to {args.output_file}")

if __name__ == "__main__":
    main()