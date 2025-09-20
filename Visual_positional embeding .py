import numpy as np
import matplotlib.pyplot as plt

def get_positional_embeddings(sequence_length, d_model):
    position = np.arange(sequence_length)[:, np.newaxis]
    div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
    pe = np.zeros((sequence_length, d_model))
    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term)
    return pe

sequence_length = 50
d_model = 128
positional_embeddings = get_positional_embeddings(sequence_length, d_model)

plt.figure(figsize=(12, 6))
plt.imshow(positional_embeddings, cmap='viridis', aspect='auto')
plt.title('Positional Embeddings')
plt.xlabel('Embedding Dimension')
plt.ylabel('Position in Sequence')
plt.colorbar(label='Value')
plt.show()

plt.figure(figsize=(12, 6))
plt.plot(positional_embeddings[0, :], label='Position 0')
plt.plot(positional_embeddings[1, :], label='Position 1')
plt.plot(positional_embeddings[2, :], label='Position 2')
plt.plot(positional_embeddings[3, :], label='Position 3')
plt.title('Positional Embeddings for First Few Positions')
plt.xlabel('Embedding Dimension')
plt.ylabel('Value')
plt.legend()
plt.grid(True)
plt.show()

