# Fine-Tuning LLaMA 3 on a Medical Dataset (QLoRA)

Fine-tunes **LLaMA 3 8B Instruct** to answer patient questions like a doctor, using QLoRA
(4-bit quantization + LoRA adapters), then merges the adapter into the base model and
evaluates the result against the base model on held-out questions.

## Files

| Notebook | What it does |
|---|---|
| `train_merge_evaluate.ipynb` | **The main notebook.** Trains the QLoRA adapter on 1,000 patient–doctor conversations from [`ruslanmv/ai-medical-chatbot`](https://huggingface.co/datasets/ruslanmv/ai-medical-chatbot), merges it into LLaMA 3 8B Instruct, and compares base vs fine-tuned on 30 held-out questions. |
| `notebook715c094985.ipynb` | Original training notebook (TRL `SFTTrainer`), kept for reference. |
| `notebookb22f99fb00.ipynb` | Original merge attempt, kept for reference. It failed because it ran without a GPU and upgraded packages without restarting the kernel. |

## Training setup

- Base model: LLaMA 3 8B Instruct, loaded in 4-bit NF4 with double quantization (bitsandbytes)
- LoRA: rank 16, alpha 32, dropout 0.05, on all attention and MLP projections (`q,k,v,o,gate,up,down`)
- Data: 1,000 shuffled conversations (seed 65), formatted with LLaMA 3's chat template, 90/10 train/validation split; loss computed only on the doctor's answer
- Training: Hugging Face `Trainer` + PEFT, 1 epoch, learning rate 2e-4, paged AdamW, gradient checkpointing, max sequence length 512

## Evaluation

`train_merge_evaluate.ipynb` scores both models on 30 patient questions that were never used in
training (rows 1000–1029 after the same shuffle):

- **ROUGE-L F1** between each model's answer and the real doctor's answer
- **Perplexity on the doctor's answers**: how likely each model finds the real answer (lower means it learned the doctor's style and content)
- **Answer length** compared with the doctors' answers

The notebook also writes every answer side by side to `results/eval_samples.csv` in its Kaggle output.

## Results

Base LLaMA 3 8B Instruct vs the merged QLoRA fine-tune, on 30 held-out patient questions:

| Model | ROUGE-L F1 (higher is better) | Perplexity on doctor answers (lower is better) | Avg answer length (words) |
|---|---|---|---|
| LLaMA 3 8B Instruct (base) | 0.111 | 29.50 | 136.5 |
| + QLoRA fine-tune (merged) | 0.141 | 8.72 | 114.3 |

- **Perplexity on real doctor answers fell 70% (29.5 to 8.7)** and **ROUGE-L rose 27% (0.111 to 0.141)**: the fine-tuned model writes much more like the doctors in the dataset.
- Training took 28.7 minutes on one Kaggle T4 (QLoRA, 42M trainable parameters, 0.52% of the model). Validation loss went from 4.70 to 4.44.
- What it learned is mostly the dataset's style: short, doctor-like replies that often recommend seeing a specialist. The base model gives longer, more explanatory answers. Better data (and more of it) would be needed for clinical substance.

Full numbers: [`results/RESULTS.md`](results/RESULTS.md) and [`results/metrics.json`](results/metrics.json).

## How to run

1. Open `train_merge_evaluate.ipynb` on Kaggle with **Accelerator: GPU T4 x2** and Internet on.
2. Add the LLaMA 3 model as an input (Models > `llama-3` > Transformers > `8b-chat-hf`).
3. Save Version > Save & Run All. The whole run takes about an hour.
4. The adapter is saved to `adapter/` and the results to `results/` in the notebook output.

## Limitations

- Trained on only 1,000 conversations for 1 epoch, as a demonstration of the method.
- ROUGE-L and perplexity measure similarity to one doctor's answer, not medical correctness. The model is not a medical device and its answers should not be used for diagnosis or treatment.

## Tech stack

PyTorch, Hugging Face Transformers, PEFT (LoRA), TRL, bitsandbytes, Datasets, rouge-score, Weights & Biases, Kaggle GPUs.
