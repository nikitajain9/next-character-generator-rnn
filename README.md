# Character-Level Text Generator (RNN)

This project implements a character-level language model using a SimpleRNN.
The model predicts the next character given a sequence of previous characters
and generates text using temperature-based probabilistic sampling.

## Features
- Character-level tokenization
- SimpleRNN architecture
- Dropout & early stopping
- Temperature-controlled text generation
- Offline inference (no API, no frontend)

## How to Run
```bash
pip install -r requirement.txt
python inference.py
