# Fine-Tuning LLaMA 3 on a Medical Dataset (QLoRA)

Fine-tunes **LLaMA 3 8B Instruct** to answer patient questions like a doctor, using QLoRA
(4-bit quantization + LoRA adapters), then merges the adapter into the base model and
evaluates the result against the base model on held-out questions.

## Files

| Notebook | What it does |
|---|---|
| `notebook715c094985.ipynb` | Fine-tunes LLaMA 3 8B Instruct with QLoRA on 1,000 patient–doctor conversations from [`ruslanmv/ai-medical-chatbot`](https://huggingface.co/datasets/ruslanmv/ai-medical-chatbot) and saves the LoRA adapter. |
| `merge_and_evaluate.ipynb` | Merges the adapter into the base model, compares base vs fine-tuned on 30 held-out questions, saves the merged model (optionally to the Hugging Face Hub). |
| `notebookb22f99fb00.ipynb` | Earlier merge attempt, kept for reference. It failed because it ran without a GPU and upgraded packages without restarting the kernel; `merge_and_evaluate.ipynb` replaces it. |

## Training setup

- Base model: LLaMA 3 8B Instruct, loaded in 4-bit NF4 with double quantization (bitsandbytes)
- LoRA: rank 16, alpha 32, dropout 0.05, on all attention and MLP projections (`q,k,v,o,gate,up,down`)
- Data: 1,000 shuffled conversations (seed 65), formatted with the ChatML chat template, 90/10 train/validation split
- Trainer: TRL `SFTTrainer`, 1 epoch, learning rate 2e-4, paged AdamW, max sequence length 512, logged to Weights & Biases

## Evaluation

`merge_and_evaluate.ipynb` scores both models on 30 patient questions that were never used in
training (rows 1000–1029 after the same shuffle):

- **ROUGE-L F1** between each model's answer and the real doctor's answer
- **Perplexity on the doctor's answers**: how likely each model finds the real answer (lower means it learned the doctor's style and content)
- **Answer length** compared with the doctors' answers

Results are written to [`results/RESULTS.md`](results/RESULTS.md), with every answer side by side in `results/eval_samples.csv`.

## How to run

1. Run `notebook715c094985.ipynb` on Kaggle (GPU) to train and save the adapter. Add `HUGINGFACE_TOKEN` and `WANDB_TOKEN` as Kaggle secrets.
2. Open `merge_and_evaluate.ipynb` on Kaggle with **Accelerator: GPU T4 x2**, add the LLaMA 3 model and the training notebook's output as inputs.
3. Run the install cell, **restart the kernel**, then run all cells.
4. Commit the `results/` folder it produces to this repo.

## Limitations

- Trained on only 1,000 conversations for 1 epoch, as a demonstration of the method.
- ROUGE-L and perplexity measure similarity to one doctor's answer, not medical correctness. The model is not a medical device and its answers should not be used for diagnosis or treatment.

## Tech stack

PyTorch, Hugging Face Transformers, PEFT (LoRA), TRL, bitsandbytes, Datasets, rouge-score, Weights & Biases, Kaggle GPUs.
