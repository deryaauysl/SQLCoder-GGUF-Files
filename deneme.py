# duzgun calismiyor, deneme amacli yazildi, eksik ve hatali olabilir
# calisma sekli test dosyasindaki main.py ile benzer, argumanlari girmek gerekli


import argparse
import json
import pandas as pd
from llama_cpp import Llama

def main():
    # Get command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("-q", "--questions_file", type=str, required=True)
    parser.add_argument("-m", "--model", type=str, required=True)
    parser.add_argument("-f", "--prompt_file", type=str, required=True)
    parser.add_argument("-o", "--output_file", type=str, required=True)
    parser.add_argument("-n", "--num_questions", type=int, default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    
    # Load model
    print("Loading model...")
    llm = Llama(model_path=args.model, n_ctx=512, n_threads=2)
    
    # Load questions
    df = pd.read_csv(args.questions_file)
    if args.num_questions:
        df = df.head(args.num_questions)
    
    # Load prompt template
    with open(args.prompt_file, 'r') as f:
        prompt_template = f.read()
    
    # Process each question
    results = []
    for idx, row in df.iterrows():
        question = row.get('question', '')
        prompt = prompt_template.replace("{question}", question)
        
        try:
            output = llm(prompt, max_tokens=100)
            generated_sql = output['choices'][0]['text'].strip()
            status = 'success'
        except:
            generated_sql = ''
            status = 'error'
        
        results.append({
            'question': question,
            'generated_sql': generated_sql,
            'ground_truth': row.get('query', ''),
            'status': status
        })
        
        if args.verbose:
            print(f"Done: {idx + 1}/{len(df)}")
    
    # Save results
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Saved {len(results)} results to {args.output_file}")

if __name__ == "__main__":
    main()