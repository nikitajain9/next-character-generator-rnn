import numpy as np
import pickle
from tensorflow.keras.models import load_model

# -------- Load artifacts --------
model = load_model("char_rnn_model.h5")

with open("char_to_idx.pkl", "rb") as f:
    char_to_idx = pickle.load(f)

with open("idx_to_char.pkl", "rb") as f:
    idx_to_char = pickle.load(f)

SEQ_LEN = 10   

# -------- Temperature sampling --------
def sample_with_temperature(preds, temperature=1.0):
    preds = np.asarray(preds).astype("float64")
    preds = np.log(preds + 1e-8) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    return np.random.choice(len(preds), p=preds)

# -------- Text generation --------
def generate_text(seed_text, length=300, temperature=1.0):
    generated = seed_text

    for _ in range(length):
        encoded = [char_to_idx[ch] for ch in generated[-SEQ_LEN:]]
        encoded = np.array(encoded).reshape(1, -1)

        preds = model.predict(encoded, verbose=0)[0]
        next_idx = sample_with_temperature(preds, temperature)

        generated += idx_to_char[next_idx]

    return generated

# -------- Run inference --------
if __name__ == "__main__":
    seed = "once upon a time "
    
    print("\n--- Temperature 0.5 ---")
    print(generate_text(seed, temperature=0.5))

    print("\n--- Temperature 1.0 ---")
    print(generate_text(seed, temperature=1.0))

    print("\n--- Temperature 1.2 ---")
    print(generate_text(seed, temperature=1.2))
