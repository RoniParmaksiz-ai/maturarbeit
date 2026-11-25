import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from transformers import modeling as attn_mask_utils

model_name = "jinaai/jina-embeddings-v5-text-nano"

# Load model
model = AutoModel.from_pretrained(
    model_name,
    trust_remote_code=True,
    _attn_implementation="flash_attention_2",
    dtype=torch.bfloat16
)

# Activate classification adapter
task = "classification"

model.load_adapter(
    model_name,
    adapter_name=task,
    adapter_kwargs={"subfolder": task},
    max_length=8192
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

print(embeddings)



# need to test this new embedder than embedd first data









#@inproceedings{dao2022flashattention,
#title={Flash{A}ttention: Fast and Memory-Efficient Exact Attention with {IO}-Awareness},
#author={Dao, Tri and Fu, Daniel Y. and Ermon, Stefano and Rudra, Atri and R{\'e}, Christopher},
#booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
#year={2022}

#@inproceedings{dao2023flashattention2,
#title={Flash{A}ttention-2: Faster Attention with Better Parallelism and Work Partitioning},
#author={Dao, Tri},
#booktitle={International Conference on Learning Representations (ICLR)},
#year={2024}




#@article{akram2026jina,
#title={jina-embeddings-v5-text: Task-Targeted Embedding Distillation},
#author={Mohammad Kalim Akram and Saba Sturua and Nastia Havriushenko and Quentin Herreros and Michael G{\"u}nther and Maximilian Werk and Han Xiao},
#journal={arXiv preprint arXiv:2602.15547},
#year={2026}

