from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
import torch

model_path = "ibm-granite/granite-3.3-2b-instruct"
device = "cuda"  # or "cpu" if you do not have GPU

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map=device,
    torch_dtype=torch.bfloat16,  # Use float16 if bfloat16 is not supported
)
tokenizer = AutoTokenizer.from_pretrained(model_path)

conv = [{"role": "user", "content": "Take a current environmental issue and work backward to devise an innovative prevention strategy that could have averted the problem."}]

# Apply chat template and tokenize the input
input_ids = tokenizer.apply_chat_template(
    conv,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt"
).to(device)

set_seed(42)
output = model.generate(
    input_ids=input_ids,
    max_new_tokens=8192,
)

prediction = tokenizer.decode(
    output[0, input_ids.shape[1]:],  # Get only the generated part
    skip_special_tokens=True
)
print(prediction)
