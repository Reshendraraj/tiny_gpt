# # import torch
# # import torch.nn as nn
# # import torch.nn.functional as F
# # import random
# # from transformer import Block
# # print(torch.__version__)
# # print(torch.cuda.is_available())
# # print("GPU name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")

# # # Check if PyTorch with ROCm is installed
# # # try:
# # #     import torch
# # #     print("PyTorch version:", torch.__version__)
# # #     print("ROCm available:", torch.cuda.is_available())  # Might work with ROCm
# # # except:
# # #     print("ROCm not properly installed")

# # x=[
# #     "This is the first sentence",
# #     "Multi-head splitting: C=12 features split into n_head=3 heads with head_size=4 each",
# #     "Transpose purpose: Brings heads dimension forward for parallel processing",
# #     "Attention shape: [B, n_head, T, T] - each head has its own T×T attention matrix",
# #     "Final reshape: Combines heads back to original feature dimension",
# #     "india won the cricket match",
# #     "i love chai samosa",
# #     "weather is so cool and pleasengt today"
    
# # ]

# # # corpus = list(map(lambda s: s + " <END>", x))
# # # text = " ".join(corpus)
# # # print(text)
# # corpus = [s + "<END>" for s in x]
# # text = " ".join(corpus)
# # #print (text)

# # words = list(set(text.split()))
# # #print(words)

# # vocab_size=len(words)
# # print(vocab_size)

# # word2idx = {w: i for i, w in enumerate(words)}
# # #print("word2idx : ", word2idx)

# # idx2word = {i: w for w, i in word2idx.items()} 
# # #print("idx2word : ", idx2word) 

# # data = torch.tensor(list(map(word2idx.get, text.split())), dtype=torch.long)
# # #print(len(data))
# # print((data))

# # block_size = 6 # context length or model remembers 
# # embedding_dim = 32  # for each token 32 values in sparse matrix representation. A tensor represntation of vocabulary in some numbers and each tensor will have 32 values example as shown in tensor id 2is -hello which having 32 fp values [0.66,0.77,0.89,0.12...32 values]
# # n_heads = 2  
# # n_layers = 2 
# # lr = 1e-3 
# # epochs = 1500 

# # # def get_batch(batch_size=12):
# #     # ix = torch.randint(len(data) - block_size, (batch_size,)) # 65-6=59 in this case 16 batches of tokens 6 sequence length randomly given to the training right
# #     # x = torch.stack([data[i:i+block_size] for i in ix]) 
# #     # y = torch.stack([data[i+1:i+block_size+1] for i in ix])
# #     # return x, y

# # def get_batch(data, ix, block_size):
# #     offsets = torch.arange(block_size)
# #     all_indices = ix[:, None] + offsets 
# #     x = data[all_indices]
# #     y = data[all_indices + 1]
# #     return x, y

   


# # class TinyGPT(nn.Module):
# #     def __init__(self):
# #         super().__init__()
# #         self.token_embedding = nn.Embedding(vocab_size, embedding_dim) # token -> vector (matrix (65,32)) if tokenid=2 ->hello ->[0.66,0.77,32 values] 

# #         self.position_embedding = nn.Embedding(block_size, embedding_dim) #If sequence length = 5: positon 0->[0.12,0.34....32 values],position 1->[0.56,0.78...32 values]
# #         self.blocks = nn.Sequential(*[Block(embedding_dim, block_size, n_heads) for _ in range(n_layers)])# stack of blocks which contain multihead attention layer norm and ffd

# #         self.ln_f = nn.LayerNorm(embedding_dim)

# #         self.head = nn.Linear(embedding_dim, vocab_size) 


# #     def forward(self, idx, targets=None):
# #         B, T = idx.shape     # idx shape (16,6) {B=16 ,T=6}

        
# #         token_vectors = self.token_embedding(idx)          # (B,T,E)  Token vectors{16,6,32}
# #         positions = torch.arange(T, device=idx.device)     # (T,)    Position vectors
# #         position_vectors = self.position_embedding(positions)  # (T,E)

        
# #         x = token_vectors + position_vectors                # (B,T,E)  Combine meaning + position
        
# #         x = self.blocks(x)                                  # Context learning

# #         x = self.ln_f(x)                                    #  Normalize

# #         logits = self.head(x)                               # (B,T,V) Predict next-token scores

# #         # 7) Loss (only if training)
# #         loss = None
# #         if targets is not None:
# #             logits_flat = logits.reshape(-1, logits.size(-1))   # (B*T, V)
# #             targets_flat = targets.reshape(-1)                  # (B*T)
# #             loss = F.cross_entropy(logits_flat, targets_flat)

# #         return logits, loss
    

# # def generate(self, idx, max_new_tokens):
# #         for _ in range(max_new_tokens):
# #             idx_cond = idx[:, -block_size:]
# #             logits, _ = self(idx_cond)
# #             logits = logits[:, -1, :]
# #             probs = F.softmax(logits, dim=-1)
# #             next_idx = torch.multinomial(probs, 1)
# #             idx = torch.cat((idx, next_idx), dim=1)
# #         return idx

    
# # model = TinyGPT()
# # optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

# # batch_size = 16   # or any size you want

# # for step in range(epochs):
# #     ix = torch.randint(len(data) - block_size - 1, (batch_size,))  # ✅ create ix

# #     xb, yb = get_batch(data, ix, block_size)   # ✅ pass ix properly

# #     logits, loss = model(xb, yb)

# #     optimizer.zero_grad()
# #     loss.backward()
# #     optimizer.step()

# #     if step % 300 == 0:
# #         print(f"Step {step}, loss={loss.item():.4f}")


# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import random
# from transformer import Block  # must exist

# # ==================== DEVICE ====================
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print("Torch version:", torch.__version__)
# print("CUDA available:", torch.cuda.is_available())
# print("GPU name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")
# print("Using device:", device)

# # ==================== DATA ====================
# import sentencepiece as spm

# with open("data.txt","r",encoding="utf-8")as f:
#     text=f.read()

# spm.SentencePieceTrainer.Train(
#     input="data.txt",
#     model_prefix="bpe_tokenizer",
#     vocab_size=100,
#     model_type="bpe",
#     pad_id=0,
#     unk_id=1,
#     bos_id=2,
#     eos_id=3
# )

# sp=spm.SentencePieceProcessor()
# sp.load("bpe_tokenizer.model")

# numbers=sp.encode("text", out_type=int)
# data=torch.tensor(numbers,dtype=torch.long)
# print(data)
# vocab_size=sp.get_piece_size()
# print("Vocabulary size:", vocab_size)



# #==================== HYPERPARAMS ====================
# block_size = 8
# embedding_dim = 32
# n_heads = 2
# n_layers = 2
# lr = 1e-3
# epochs = 1500
# batch_size = 16

# # ==================== BATCHING ====================
# def get_batch(data, ix, block_size):
#     offsets = torch.arange(block_size, device=data.device)
#     all_indices = ix[:, None] + offsets
#     x = data[all_indices]
#     y = data[all_indices + 1]
#     return x, y

# # ==================== MODEL ====================
# class TinyGPT(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.token_embedding = nn.Embedding(vocab_size, embedding_dim)   # (100,32) 100 rows 32 columns for each word in vocab
#         self.position_embedding = nn.Embedding(block_size, embedding_dim)#(8,32)

#         self.blocks = nn.Sequential(*[
#             Block(embedding_dim, block_size, n_heads) for _ in range(n_layers)
#         ])

#         self.ln_f = nn.LayerNorm(embedding_dim)              #x̂ = (x - mean(x)) / std(x) normalization of layer 
#         self.head = nn.Linear(embedding_dim, vocab_size)

#     def forward(self, idx, targets=None):
#         B, T = idx.shape      # idx shape (16,8) {B=16 ,T=8}

#         token_vectors = self.token_embedding(idx)             # (B,T,E)  Token vectors{16,8,32}
#         positions = torch.arange(T, device=idx.device)       # (T,E) position vectors
#         position_vectors = self.position_embedding(positions) # (T,E) position vectors (16,8,32)

#         x = token_vectors + position_vectors                  # (B,T,E)  Combine meaning + position
#         x = self.blocks(x)                                    # Transformer block foer context learning 
#         x = self.ln_f(x)                                       # Normalize
#         logits = self.head(x)                                 # (B,T,V){16,8,100}

#         loss = None
#         if targets is not None:
#             logits_flat = logits.view(-1, logits.size(-1))
#             targets_flat = targets.view(-1)
#             loss = F.cross_entropy(logits_flat, targets_flat)

#         return logits, loss

#     @torch.no_grad()
#     def generate(self, idx, max_new_tokens):
#         for _ in range(max_new_tokens):
#             idx_cond = idx[:, -block_size:]
#             logits, _ = self(idx_cond)
#             logits = logits[:, -1, :]
#             probs = F.softmax(logits, dim=-1)
#             next_idx = torch.multinomial(probs, 1)
#             idx = torch.cat((idx, next_idx), dim=1)
#         return idx

# # ==================== TRAIN ====================
# model = TinyGPT().to(device)
# optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

# for step in range(epochs):
#     ix = torch.randint(0, len(data) - block_size - 1, (batch_size,), device=device)
#     xb, yb = get_batch(data, ix, block_size)

#     logits, loss = model(xb, yb)

#     optimizer.zero_grad(set_to_none=True)
#     loss.backward()
#     torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#     optimizer.step()

#     if step % 300 == 0:
#         print(f"Step {step}, loss={loss.item():.4f}")

# # ==================== TEST GENERATION ====================

# import sentencepiece as spm
# sp = spm.SentencePieceProcessor()
# sp.load("bpe_tokenizer.model")
# context = torch.tensor([[sp.encode("Quantum", out_type=int)[0]]], device=device)
# generated = model.generate(context, max_new_tokens=20)[0].tolist()
# print("Generated tokens:", generated)
# print("Generated text:", sp.decode(generated))

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import sentencepiece as spm
from transformer import Block   # must exist

# ==================== DEVICE ====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Torch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())
print("Device:", device)

# ==================== DATA ====================
DATA_FILE = "data.txt"
MODEL_PREFIX = "bpe_tokenizer"
VOCAB_SIZE = 100

with open(DATA_FILE, "r", encoding="utf-8") as f:
    text = f.read()

# ==================== TOKENIZER ====================
if not Path(f"{MODEL_PREFIX}.model").exists():
    spm.SentencePieceTrainer.Train(
        input=DATA_FILE,
        model_prefix=MODEL_PREFIX,
        vocab_size=VOCAB_SIZE,
        model_type="bpe",
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        character_coverage=1.0,
        normalization_rule_name="nmt_nfkc",
        input_sentence_size=1_000_000,
        shuffle_input_sentence=True
    )
    print("Tokenizer trained ✅")

sp = spm.SentencePieceProcessor()
sp.load(f"{MODEL_PREFIX}.model")

# ✅ CORRECT ENCODING
numbers = sp.encode(text, out_type=int)

# ✅ DEVICE SAFE
data = torch.tensor(numbers, dtype=torch.long, device=device)

vocab_size = sp.get_piece_size()
print("Vocab size:", vocab_size)
print("Dataset tokens:", len(data))

# ==================== HYPERPARAMS ====================
block_size = 8
embedding_dim = 32
n_heads = 2
n_layers = 2
lr = 1e-3
epochs = 1500
batch_size = 16

assert len(data) > block_size + 1, "Dataset too small for block_size"

# ==================== BATCHING ====================
def get_batch(data, ix, block_size):
    offsets = torch.arange(block_size, device=data.device)
    all_indices = ix[:, None] + offsets
    x = data[all_indices]
    y = data[all_indices + 1]
    return x, y

# ==================== MODEL ====================
class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(block_size, embedding_dim)

        self.blocks = nn.Sequential(*[
            Block(embedding_dim, block_size, n_heads) for _ in range(n_layers)
        ])

        self.ln_f = nn.LayerNorm(embedding_dim)
        self.head = nn.Linear(embedding_dim, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok = self.token_embedding(idx)                 # (B,T,E)
        pos = self.position_embedding(torch.arange(T, device=idx.device))  # (T,E)

        x = tok + pos
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1)
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, 1)
            idx = torch.cat((idx, next_idx), dim=1)
        return idx

# ==================== TRAIN ====================
model = TinyGPT().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

for step in range(epochs):
    ix = torch.randint(0, len(data) - block_size - 1, (batch_size,), device=device)
    xb, yb = get_batch(data, ix, block_size)

    logits, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step % 300 == 0:
        print(f"Step {step} | Loss {loss.item():.4f}")

# ==================== GENERATION ====================
prompt = "Quantum"
prompt_ids = sp.encode(prompt, out_type=int)

context = torch.tensor([prompt_ids], device=device)
generated = model.generate(context, max_new_tokens=30)[0].tolist()

print("\nGenerated tokens:", generated)
print("Generated text:", sp.decode(generated))
