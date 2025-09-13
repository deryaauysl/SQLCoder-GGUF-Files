try:
    from llama_cpp import Llama
    print("llama_cpp imported successfully")
    
    model_path = r"C:\sqlcoder_env\sqlcoder_gguf\models\sqlcoder-7b-2.Q2_K.gguf"
    
    print(f"Trying to load model: {model_path}")
    print("Loading with minimal settings...")
    
    llm = Llama(
        model_path=model_path,
        n_ctx=512,  # Very small context
        n_threads=2,
        verbose=True
    )
    
    print("Model loaded successfully!")
    
    # Test a simple generation
    result = llm("SELECT", max_tokens=10)
    print(f"Test generation: {result}")
    
except ImportError as e:
    print(f"Import error: {e}")
    print("Try: pip install llama-cpp-python")
    
except Exception as e:
    print(f"Model loading error: {e}")
    print("\nTroubleshooting:")
    print("1. Check if model file exists")
    print("2. Try reinstalling: pip uninstall llama-cpp-python && pip install llama-cpp-python")
    print("3. Check available RAM")