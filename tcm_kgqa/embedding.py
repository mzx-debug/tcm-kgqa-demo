from .providers import local_directory

class LocalDenseEmbedder:
    """BGE-M3 local encoder: CLS pooling + L2 normalization."""
    def __init__(self, settings):
        if not settings.get("allow_model_calls", False):
            raise RuntimeError("Model calls disabled by configuration")
        import torch
        from transformers import AutoTokenizer, AutoModel
        self.torch, self.settings = torch, settings
        path = local_directory(settings["embedding"]["model_dir"])
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True,
                                                        trust_remote_code=False)
        self.model = AutoModel.from_pretrained(path, local_files_only=True,
                                               trust_remote_code=False)
        self.model.to(settings.get("device", "cpu")).eval()

    def encode(self, texts):
        result, batch = [], self.settings["embedding"].get("batch_size", 8)
        for i in range(0, len(texts), batch):
            inputs = self.tokenizer(texts[i:i+batch], padding=True, truncation=True,
                                    max_length=self.settings["embedding"].get("max_length", 512),
                                    return_tensors="pt")
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            with self.torch.inference_mode():
                hidden = self.model(**inputs).last_hidden_state[:, 0]
                vector = self.torch.nn.functional.normalize(hidden.float(), p=2, dim=1)
            result.extend(vector.cpu().tolist())
        return result
