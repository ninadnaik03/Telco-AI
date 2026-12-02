from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

from src.utils.model_config import resolve_model_configuration

class LLM:
    def __init__(self, model_name, adapter_path=None, mode="base"):
        configuration = resolve_model_configuration(model_name, adapter_path, mode)
        self.tokenizer = AutoTokenizer.from_pretrained(configuration.base_model)
        self.model = AutoModelForCausalLM.from_pretrained(
            configuration.base_model,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        if configuration.mode == "adapter":
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(configuration.adapter_path))

    def generate(self, prompt, max_new_tokens=512):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.1
        )

        generated_tokens = outputs[0][inputs.input_ids.shape[1]:]
        return self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
