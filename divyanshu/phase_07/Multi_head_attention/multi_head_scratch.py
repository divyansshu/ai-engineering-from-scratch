import numpy as np

# softmax fn
def softmax(x):
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)
    

def split_heads(X, n_heads):
    N, d_model = X.shape # (no. of tokens x no. of features)
    d_head = d_model // n_heads
    return X.reshape(N, n_heads, d_head).transpose(1, 0, 2) # (n_heads, N, d_head)

def combine_heads(H):
    n_heads, N, d_head = H.shape
    return H.transpose(1, 0, 2).reshape(N, n_heads * d_head)

# run scaled dot product attention per head
# each head gets its own slice of Q, K, V
def mha_forward(X, Wq, Wk, Wv, Wo, n_heads):
    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv
    Qh = split_heads(Q, n_heads) # (n_heads, N, d_head)
    Kh = split_heads(K, n_heads)
    Vh = split_heads(V, n_heads)
    scores = Qh @ Kh.transpose(0, 2, 1) / np.sqrt(Qh.shape[-1])
    weights = softmax(scores)
    output = weights * Vh
    concat = combine_heads(output)
    return concat @ Wo, weights

def main():
    sentence = ['The', 'cat', 'sat', 'on', 'the', 'mat']
    d_model = 8
    n_heads = 2
    N = len(sentence)
    d_head = d_model // n_heads
    print(f"multi-head attention: heads={n_heads}, d_model={d_model}, d_head={d_head}")
    print(f'Input shape: ({N}, {d_model})')
    print(f'output shape: ({N}, {d_model})')
    
    # shape of Wq, Wk, Wv and Wo is (d_model, d_model) (8,8)
    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, (N, d_model)) # 6 x 8
    scale = np.sqrt(2.0 / (d_model + d_model))
    Wq = rng.normal(0, scale, (d_model, d_model))
    Wk = rng.normal(0, scale, (d_model, d_model))
    Wv = rng.normal(0, scale, (d_model, d_model))
    Wo = rng.normal(0, scale, (d_model, d_model))
    
    output, weights = mha_forward(X, Wq, Wk, Wv, Wo, n_heads)
    print(output)
    print()
    print(weights)
    
main()