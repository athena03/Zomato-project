"""Local language model (Qwen 2.5 0.5B Instruct through transformers) with a clean fall-back to None.

Callers treat None as 'use the deterministic stub', which the brief allows if the model cannot run.
"""
import os

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
_cache = {}


class LocalLLM:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.name = MODEL_NAME
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
        self.model.eval()

    def chat(self, system, user, max_new_tokens=128):
        """Deterministic greedy decoding (do_sample=False; no temperature is passed)."""
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        # transformers 5.x: apply_chat_template returns a BatchEncoding, so ask for a dict and unpack it
        inputs = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                    return_dict=True, return_tensors="pt")
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tokenizer.eos_token_id)
        new_tokens = out[0][inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def get_llm():
    """The shared model instance, or None if it cannot be loaded (or ZOMATO_STUB=1)."""
    if "llm" not in _cache:
        llm = None
        if os.environ.get("ZOMATO_STUB") != "1":
            try:
                llm = LocalLLM()
            except Exception as exc:
                print(f"[llm] local model unavailable ({type(exc).__name__}: {exc}); using the deterministic stub")
        _cache["llm"] = llm
    return _cache["llm"]
