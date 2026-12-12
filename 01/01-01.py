# Hugging Face Transformers library
# Basel 10/Apr/2026

import transformers
from rich.console import Console
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, GenerationConfig

# Mute Hugging Face warnings so they do not pollute the console
transformers.logging.set_verbosity_error()

# Model:Microsoft Phi-3-mini 3.8B (billion) parameters, 8 GB VRAM. Text-only, no multimodal. Requires prompt template.
# MODEL_ID = "microsoft/Phi-3-mini-4k-instruct"

# Model:Microsoft Phi-4-mini 3.8B (billion) parameters. Same size, text-only and requires a template. Better in logic, maths and coding
MODEL_NAME = "microsoft/Phi-4-mini-instruct"
CONTEXT_WINDOW_SIZE = 8192

console = Console()
console.print(f"\nTransformers", style="gold1")
print(f"transformers:     {transformers.__version__}")

# Load the model in the GPU
# IMP: The current version of the "transformers" library no longer supports the "trust_remote_code=True" parameter shown in the book
# dtype="auto" loads the weights in the precision stored in the model 
console.print(f"\nLoading model {MODEL_NAME} in the GPU", style="gold1", highlight=False)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map="cuda", torch_dtype="auto")

# The tokenizer runs in the CPU. We pass the MODEL_ID so AutoTokenizer selects the right vocabulary for the model
console.print(f"\nLoading the tokenizer for {MODEL_NAME}", style="gold1", highlight=False)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Create a pipeline (generator) and define the generation configuration, including context window size
generator = pipeline("text-generation", model=model, tokenizer=tokenizer, return_full_text=False)
gen_config = GenerationConfig(max_new_tokens=CONTEXT_WINDOW_SIZE, do_sample=False, num_return_sequences=1,
    pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id else tokenizer.eos_token_id
)

# Prompit (user input / query)
console.print(f"\nPrompting #01", style="gold1", highlight=False)
messages = [{"role": "user", "content": "Résumez Alice au pays des merveilles en deux paragraphes."}]
print(f"Question: {messages[0]['content']}")
output = generator(messages, generation_config=gen_config)
print(f"Answer: {output[0]['generated_text']}\n")

console.print(f"\nPrompting #02", style="gold1", highlight=False)
messages = [{"role": "user", "content": "Generate a training plan, 4 weeks long, to run 5 Kilometers"}]
print(f"Question: {messages[0]['content']}")
output = generator(messages, generation_config=gen_config)
print(f"Answer: {output[0]['generated_text']}\n")

console.print(f"\nPrompting #03", style="gold1", highlight=False)
messages = [{"role": "user", "content": "Dime la receta del pollo al horno"}]
print(f"Question: {messages[0]['content']}")
output = generator(messages, generation_config=gen_config)
print(f"Answer: {output[0]['generated_text']}\n")

console.print(f"\nPrompting #04", style="gold1", highlight=False)
messages = [{"role": "user", "content": "An wie vielen Städten kommt der Rhein vorbei?"}]
print(f"Question: {messages[0]['content']}")
output = generator(messages, generation_config=gen_config)
print(f"Answer: {output[0]['generated_text']}\n")

# Hardware Monitoring (nvidia-smi) during execution on the RTX 3060:
# VRAM Usage: The model reserves approximately 7.7 GB
# Compute Load: GPU utilization peaks at 68% during the generation phase, with power consumption stabilized around 102W
# Thermal Management: Temperature around 53°C with the fans running at 53%
