from langchain_text_splitters import RecursiveCharacterTextSplitter 

text="""================================================================================
THE TRANSFORMER ARCHITECTURE: AN OVERVIEW
================================================================================

1. INTRODUCTION
---------------
Introduced by Vaswani et al. in the 2017 paper "Attention Is All You Need," the 
Transformer is a deep learning architecture designed to process sequential data 
such as natural language. Unlike older recurrent models (RNNs, LSTMs) that read 
text one word at a time, Transformers process entire sequences in parallel, 
allowing them to scale efficiently and capture long-range context.

2. CORE COMPONENTS
------------------
A standard Transformer consists of an Encoder-Decoder structure, though many 
modern models use only one half (e.g., BERT uses only the Encoder; GPT models 
use only the Decoder).

A. Input Embeddings & Positional Encoding
   - Tokenization: Input text is split into smaller units (words or subwords) 
     and mapped to integer IDs.
   - Embeddings: Each token ID is converted into a dense numerical vector that 
     captures semantic meaning.
   - Positional Encoding: Because the model processes all tokens simultaneously 
     rather than sequentially, mathematical vectors (using sine/cosine functions 
     or learned parameters) are added to the embeddings to inject information 
     about word order.

B. Self-Attention Mechanism
   - Self-attention allows every token in a sequence to look at every other 
     token to determine how much focus (weight) to place on them when building 
     context.
   - Queries (Q), Keys (K), and Values (V): Each token embedding is projected 
     into three vectors. The dot product of a token's Query with all other 
     tokens' Keys determines attention scores, which are scaled, passed through 
     a Softmax function, and multiplied by the Value vectors.
   - Formula: Attention(Q, K, V) = softmax( (Q * K^T) / sqrt(d_k) ) * V

C. Multi-Head Attention
   - Instead of performing a single attention calculation, the model runs 
     multiple attention mechanisms ("heads") in parallel.
   - Each head learns to focus on different types of relationships (e.g., 
     grammar, coreference, or semantic similarity), and their outputs are 
     concatenated and linearly projected.

D. Feed-Forward Networks (FFN)
   - Following the attention sub-layer, each token vector passes independently 
     through a standard Multi-Layer Perceptron (MLP) consisting of two linear 
     transformations with a non-linear activation function (such as ReLU or GELU) 
     in between.

E. Residual Connections & Layer Normalization
   - Residual (skip) connections add the input of a sub-layer directly to its 
     output to prevent vanishing gradients in deep networks.
   - Layer Normalization stabilizes training by normalizing the activations 
     across features for each token.

3. ENCODER VS. DECODER
----------------------
- The Encoder: A stack of identical layers (each containing Multi-Head 
  Self-Attention and a Feed-Forward Network) that reads the input sequence and 
  builds a rich contextual representation.
- The Decoder: A stack of identical layers that generates the output sequence 
  one token at a time. It includes:
  1. Masked Self-Attention: Prevents tokens from attending to future tokens 
     during training so predictions remain strictly causal.
  2. Cross-Attention: Allows the decoder to attend to the encoder's output 
     representations.
  3. Feed-Forward Network.

4. OUTPUT GENERATION
--------------------
At the top of the decoder stack, a final Linear layer projects the output vectors 
into the size of the model's vocabulary (logits). A Softmax layer converts these 
logits into probabilities, and a decoding strategy (such as greedy search, beam 
search, or temperature sampling) selects the next token.

================================================================================
"""

splitter=RecursiveCharacterTextSplitter(
  chunk_size=400,
  chunk_overlap=50,
)

chunks=splitter.split_text(text)
print(chunks[0])