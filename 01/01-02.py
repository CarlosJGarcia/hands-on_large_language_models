# Downloads from Hugging Face and uses OpenAI's GPT-2 model
# GPT: Generative Pre-trained Transformer
# Basel, 29/Apr/2026
# NVIDIA GeForce RTX 3060 : 67% GPU, 52% RAM (6GB of 12GB), 84W (max 170W), fan 0%
# GPT-2 uses Attention instead of recurrence or convolution. This was a revolution in 2019.

import re
import transformers
from rich.console import Console
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, GenerationConfig

def text_cleanup(text):
    # 1. Remove leading/trailing garbage
    text = text.strip()
    
    # 2. Fix tokenization artifacts (e.g., "Hello , world" -> "Hello, world")
    text = re.sub(r'\s+([,.!?;:])', r'\1', text)
    
    # 3. Fix quotes that are separated from words (e.g., '" Hello "' -> '"Hello"')
    text = re.sub(r'(\s)"\s+', r'\1"', text)
    text = re.sub(r'\s+"(\s)', r'"\1', text)
    
    # 4. Collapse multiple newlines into professional paragraph breaks
    # This turns 3+ newlines into exactly 2.
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    # 5. Remove "The Nolan Artifacts" (Random punctuation strings like ,,, or ...)
    text = re.sub(r',{2,}', ',', text) # Fixes ,,,
    text = re.sub(r'\.{4,}', '...', text) # Fixes ......
    
    # 6. The "Cliffhanger" Fix: 
    # Base models often stop mid-sentence because they hit max_new_tokens.
    # Find the last sentence-ending punctuation and cut off the trailing fragment.
    last_punctuation = max(text.rfind('.'), text.rfind('?'), text.rfind('!'))
    if last_punctuation != -1:
        text = text[:last_punctuation + 1]
        
    return text


#MODEL_ID = "openai-community/gpt2-medium"
MODEL_NAME = "openai-community/gpt2-xl"


console = Console()
console.print(f"\nTransformers", style="gold1")
print(f"transformers: {transformers.__version__}")

# Load OpenAI GPT-2 in the NVIDIA GPU
console.print(f"\nLoading model {MODEL_NAME} in the GPU", style="gold1", highlight=False)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map="cuda", torch_dtype="auto")

# Load the right tokenizer
# GPT-2 Tokernizer was 'encoder.py' with eventually became Tiktoken
# This code uses AutoTokenizer, the HF tokenizer, written in Rust, with the GPT-2 token IDs (vocabulary)
console.print(f"\nLoading the tokenizer for {MODEL_NAME}", style="gold1", highlight=False)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# Create a pipeline (generator)
generator = pipeline("text-generation", model=model, tokenizer=tokenizer, return_full_text=False)
console = Console()
console.print(f"Generator created.", style="gold1")

# Define the generation configuration
gen_config = GenerationConfig(
    max_new_tokens=500,
    do_sample=True,              # Enable Sampling (Adds randomness to break loops)
    temperature=0.7,             # Temperature (Higher = more creative, Lower = more focused. 0.7 is a sweet spot)
    top_p=0.9,                   # Top-P / Nucleus Sampling (Ignores low-probability "junk" words)
    repetition_penalty=1.2,      # Repetition Penalty (The most direct fix for your specific issue)
    no_repeat_ngram_size=3,      # No Repeat N-Gram Size (Prevents any 3-word sequence from appearing twice)
    num_return_sequences=1,
    pad_token_id=tokenizer.eos_token_id
)
console.print(f"Generation configuration done.", style="gold1")

# GPT-2 is a text-completion model (it just tries to predict the next word)
# To use it, pass the prompt as a simple string instead of a "chat" list

# Few-shot prompt
prompt = "Fact: The grass is, completion: green. Fact: The sun, completion: shines. Fact: the sky is"
output = generator(prompt, generation_config=gen_config)
output_cleaned = text_cleanup(output[0]['generated_text'])

print(f"\nQuestion: {prompt}")
print(f"Answer: {output_cleaned}\n")


# Prompting using the "chat" schema doesn't work with GPT-2
#messages = [{"role": "user", "content": "Generate a training plan, 4 weeks long, to run 5 Kilometers"}]
#output = generator(messages, generation_config=gen_config)
#print(output[0]["generated_text"])
#print()