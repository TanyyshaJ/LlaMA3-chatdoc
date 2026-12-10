# Results

| Model | ROUGE-L F1 (higher is better) | Perplexity on doctor answers (lower is better) | Avg answer length (words) |
|---|---|---|---|
| LLaMA 3 8B Instruct (base) | 0.111 | 29.50 | 136.5 |
| + QLoRA fine-tune (merged) | 0.141 | 8.72 | 114.3 |

Held-out set: 30 patient questions from `ruslanmv/ai-medical-chatbot` never used in training (perplexity over the 29 with finite fp16 logits). Doctor answers average 82.8 words. Greedy decoding, max 200 new tokens.

Training: 895 examples, 1 epoch, 28.7 min on a Kaggle T4. Training loss 5.82 -> 4.76; validation loss 4.70 -> 4.44.
