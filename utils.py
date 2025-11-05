from transformers import pipeline

reflector = pipeline("text-generation", model="gpt2")

def log_session(results):
    with open('logs/session.log', 'w') as f:
        f.write(str(results))

def reflect_and_improve(results):
    prompt = f"Analyze crawls: {results}. Suggest LLM-native improvements for better planning or decisions."
    return reflector(prompt, max_length=150)[0]['generated_text']