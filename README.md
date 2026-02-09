# TinyGPT

A minimal implementation of a GPT-style transformer language model built with PyTorch. This project demonstrates the core concepts of transformer architecture including self-attention, multi-head attention, and causal language modeling.

## Features

- **Custom Transformer Architecture**: Implementation from scratch including self-attention heads, multi-head attention, and feed-forward networks
- **BPE Tokenization**: Uses SentencePiece for Byte-Pair Encoding tokenization
- **GPU Support**: Automatically detects and uses CUDA if available
- **Text Generation**: Includes autoregressive text generation capability

## Architecture

### Model Components

- **Token Embedding**: Maps tokens to dense vector representations
- **Positional Embedding**: Encodes position information for each token
- **Transformer Blocks**: Stack of transformer layers with:
  - Multi-head self-attention
  - Feed-forward networks
  - Layer normalization
  - Residual connections
- **Language Model Head**: Final linear layer for next-token prediction

### Hyperparameters

```python
block_size = 8          # Context window size
embedding_dim = 32      # Embedding dimension
n_heads = 2             # Number of attention heads
n_layers = 2            # Number of transformer blocks
lr = 1e-3               # Learning rate
epochs = 1500           # Training iterations
batch_size = 16         # Batch size
vocab_size = 100        # Tokenizer vocabulary size
```

## Requirements

```bash
torch
sentencepiece
```

Install dependencies:
```bash
pip install torch sentencepiece
```

## File Structure

```
.
├── training.py          # Main training script and model definition
├── transformer.py       # Transformer block components
├── data.txt            # Training data (required)
└── README.md           # This file
```

## Usage

### 1. Prepare Your Data

Create a `data.txt` file with your training text:

```bash
echo "Your training text here..." > data.txt
```

### 2. Train the Model

Run the training script:

```bash
python training.py
```

The script will:
- Train a BPE tokenizer on your data (first run only)
- Train the TinyGPT model for 1500 steps
- Generate sample text using the prompt "Quantum"

### 3. Generated Output

After training, the model will generate text starting with your prompt. Example output:

```
Generated tokens: [token_ids...]
Generated text: Quantum [generated continuation...]
```

## How It Works

### Training Process

1. **Tokenization**: Text is converted to tokens using BPE
2. **Batching**: Random sequences of length `block_size` are sampled
3. **Forward Pass**: Model predicts next token for each position
4. **Loss Calculation**: Cross-entropy loss between predictions and targets
5. **Backpropagation**: Gradients computed and model updated
6. **Generation**: Trained model generates text autoregressively

### Key Mechanisms

**Self-Attention**: Each position attends to previous positions in the sequence using a causal mask

**Multi-Head Attention**: Multiple attention heads process information in parallel, then concatenate

**Residual Connections**: Skip connections around attention and feed-forward layers for better gradient flow

**Layer Normalization**: Normalizes activations for stable training

## Transformer Components

### SelfAttentionHead
- Computes attention scores between all token pairs
- Uses causal masking to prevent looking ahead
- Scales attention by √(head_size)

### MultiHeadAttention
- Runs multiple attention heads in parallel
- Projects concatenated outputs back to embedding dimension

### FeedForward
- Two-layer MLP with ReLU activation
- Expands to 4× embedding dimension then projects back

### Block
- Combines multi-head attention and feed-forward
- Applies layer normalization and residual connections

## Customization

### Adjust Model Size

Modify hyperparameters in `training.py`:
- Increase `embedding_dim` for larger representations
- Add more `n_layers` for deeper models
- Increase `n_heads` for more attention patterns
- Expand `block_size` for longer context

### Change Training Data

Replace `data.txt` with your own corpus. Larger datasets will produce better results.

### Modify Generation

Change the generation parameters:
```python
prompt = "Your prompt here"
max_new_tokens = 50  # Generate more tokens
```

## Technical Details

- **Device Management**: Automatically uses CUDA if available, falls back to CPU
- **Gradient Clipping**: Clips gradients to norm of 1.0 for stability
- **AdamW Optimizer**: Uses AdamW with learning rate 1e-3
- **Causal Masking**: Ensures autoregressive property during training

## Limitations

- Small model size (32-dim embeddings) limits capacity
- Short context window (8 tokens) limits coherence
- Minimal training data and epochs
- No validation set or early stopping
- Single-threaded data loading

## Future Improvements

- [ ] Add validation set and metrics
- [ ] Implement learning rate scheduling
- [ ] Support for larger datasets with DataLoader
- [ ] Model checkpointing and resume training
- [ ] Temperature and top-k/top-p sampling
- [ ] Flash attention for efficiency
- [ ] Mixed precision training

## License

This is an educational project demonstrating transformer concepts.

## Acknowledgments

Inspired by Andrej Karpathy's nanoGPT and "Attention Is All You Need" paper.
