# this code for evaluating SQL queries depends on logic of the helper functions defined in eval.py
# it is used to compare the results of a SQL query against a reference result
# easily understandable 

import argparse
import os
import json
import pandas as pd
import time

def format_prompt(template, row):
    """
    Format the prompt template with question data
    """
    # Convert values to strings and handle NaN/None values
    question = str(row.get('question', '')) if pd.notna(row.get('question', '')) else ''
    db_name = str(row.get('db_name', '')) if pd.notna(row.get('db_name', '')) else ''
    instructions = str(row.get('instructions', '')) if pd.notna(row.get('instructions', '')) else ''
    
    # Replace placeholders in template
    prompt = template.replace("{question}", question)
    prompt = prompt.replace("{db_name}", db_name)
    
    # Add any metadata if available
    if '{instructions}' in template:
        prompt = prompt.replace("{instructions}", instructions)
    
    return prompt

def run_llama_cpp_eval(args):
    """
    Run evaluation using llama.cpp model
    """
    try:
        from llama_cpp import Llama
    except ImportError:
        raise ImportError("llama-cpp-python not installed. Run: pip install llama-cpp-python")
    
    print("Loading llama.cpp model...")
    
    # Load the GGUF model
    try:
        llm = Llama(
            model_path=args.model,
            n_ctx=4096,  # Context window
            n_threads=8,  # Number of threads
            verbose=args.verbose
        )
        print("Model loaded successfully!")
    except Exception as e:
        raise Exception(f"Failed to load model: {e}")
    
    # Load questions
    print(f"Loading questions from: {args.questions_file}")
    df = pd.read_csv(args.questions_file)
    
    # Limit questions if specified
    if args.num_questions:
        df = df.head(args.num_questions)
        print(f"Processing {args.num_questions} questions")
    else:
        print(f"Processing all {len(df)} questions")
    
    # Load prompt template
    with open(args.prompt_file, 'r') as f:
        prompt_template = f.read()
    
    results = []
    
    for idx, row in df.iterrows():
        if args.verbose:
            print(f"Processing question {idx + 1}/{len(df)}")
        
        # Format the prompt
        prompt = format_prompt(prompt_template, row)
        
        try:
            # Generate SQL with timeout
            start_time = time.time()
            output = llm(
                prompt,
                max_tokens=512,
                temperature=0.1,
                top_p=0.9,
                stop=["</s>", "\n\n"],
                echo=False
            )
            generation_time = time.time() - start_time
            
            if generation_time > args.timeout_gen:
                print(f"Warning: Generation took {generation_time:.2f}s (timeout: {args.timeout_gen}s)")
            
            generated_sql = output['choices'][0]['text'].strip()
            
            result = {
                'question': str(row.get('question', '')) if pd.notna(row.get('question', '')) else '',
                'db_name': str(row.get('db_name', '')) if pd.notna(row.get('db_name', '')) else '',
                'ground_truth': str(row.get('query', '')) if pd.notna(row.get('query', '')) else '',
                'generated_sql': generated_sql,
                'status': 'success'
            }
        except Exception as e:
            result = {
                'question': row.get('question', ''),
                'db_name': row.get('db_name', ''),
                'ground_truth': row.get('query', ''),
                'generated_sql': '',
                'status': f'error: {str(e)}'
            }
        
        results.append(result)
        
        if args.verbose:
            print(f"Generated: {result['generated_sql'][:100]}...")
    
    # Save results
    print(f"Saving results to: {args.output_file}")
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Print summary
    successful = sum(1 for r in results if r['status'] == 'success')
    print(f"\nEvaluation complete!")
    print(f"Successful generations: {successful}/{len(results)}")
    print(f"Results saved to: {args.output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    # Essential data-related parameters
    parser.add_argument("-q", "--questions_file", type=str, required=True)
    parser.add_argument("-n", "--num_questions", type=int, default=None)
    parser.add_argument("-db", "--db_type", type=str, required=True)
    
    # Model parameters - simplified for llama_cpp
    parser.add_argument("-m", "--model", type=str, required=True)
    
    # Inference parameters
    parser.add_argument("-f", "--prompt_file", type=str, required=True)
    parser.add_argument("-b", "--num_beams", type=int, default=1)
    
    # Execution parameters
    parser.add_argument("-o", "--output_file", type=str, required=True)
    parser.add_argument("-t", "--timeout_gen", type=float, default=30.0)
    parser.add_argument("-v", "--verbose", action="store_true")

    args = parser.parse_args()

    # Set default questions file if needed
    if not os.path.exists(args.questions_file):
        default_file = f"data/questions_gen_{args.db_type}.csv"
        if os.path.exists(default_file):
            args.questions_file = default_file
            print(f"Using default questions file: {default_file}")
        else:
            raise FileNotFoundError(f"Questions file not found: {args.questions_file}")

    # Validate model file exists
    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Model file not found: {args.model}")

    # Validate prompt file exists
    if not os.path.exists(args.prompt_file):
        raise FileNotFoundError(f"Prompt file not found: {args.prompt_file}")

    # Run llama_cpp evaluation
    print(f"Running llama_cpp evaluation with model: {args.model}")
    print(f"Questions file: {args.questions_file}")
    print(f"Output file: {args.output_file}")
    
    try:
        run_llama_cpp_eval(args)
    except Exception as e:
        print(f"Evaluation failed: {e}")