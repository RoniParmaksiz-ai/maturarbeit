import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

model_name = "jinaai/jina-embeddings-v3-hf"

# Load model
model = AutoModel.from_pretrained(
    model_name,
    dtype=torch.float32
)

# Activate classification adapter
task = "classification"

model.load_adapter(
    model_name,
    adapter_name=task,
    adapter_kwargs={"subfolder": task}
)

model.set_adapter(task)
model.eval()

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

texts = [
    "Die Schweiz muss ihre Beziehungen zur Europäischen Union stärken.",
    "Die Schweiz muss ihre Unabhängigkeit und Souveränität bewahren."
]

encoded = tokenizer(
    texts,
    padding=True,
    truncation=True,
    return_tensors="pt"
)

# Generate embeddings
with torch.no_grad():
    outputs = model(**encoded)

# Mean pooling
attention_mask = encoded["attention_mask"].unsqueeze(-1)

embeddings = (
    outputs.last_hidden_state * attention_mask
).sum(dim=1) / attention_mask.sum(dim=1)

# Normalize embeddings
embeddings = F.normalize(embeddings, p=2, dim=1)

print("Embedding shape:", embeddings.shape)

# succesfully installed an embedder now gonna test some transcripts then use them for my test model afterwards do the real deal