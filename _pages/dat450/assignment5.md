---
layout: page
title: 'DAT450/DIT249: Programming Assignment 5: Fine-Tuning with Examples and Preferences via SFT, LoRA, and DPO.'
permalink: /courses/dat450/assignment5/
description:
nav: false
nav_order: 4
---

# DAT450/DIT249: Programming Assignment 5: Fine-Tuning with Examples and Preferences via SFT, LoRA, and DPO.

Suppose you ask a language model to summarise a school announcement in one sentence. It might give you a good summary, add details that were never in the announcement, or write text in a completely different style. In this assignment, you will see how the model's answers change when you train it to follow instructions.

You will start with **OLMo-2-0425-1B**, a model that has already learned to predict what comes next in text. Then you will teach it using examples from **alpaca-cleaned**. An example might say "Translate into Swedish", give the input "Good morning", and show the answer "God morgon". You will follow this example through the code in Step 1.

You will compare four versions of the model.

1. **Pretrained.** Try the starting model so you have something to compare with.
2. **Full supervised fine-tuning (SFT).** Show the model instructions and example answers, and let all its weights change as it learns to predict those answers.
3. **LoRA SFT.** Use the same examples. Keep the original weights fixed and train small additions to selected layers called adapters.
4. **LoRA after DPO.** Start with the LoRA SFT model. For each prompt, use two answers and a choice of which one is better. Direct Preference Optimization (DPO) uses that choice to continue training the adapter.

### Submission

Please submit your work [in Canvas](https://canvas.chalmers.se/courses/41332/assignments/142928). **Submission deadline: December 7.**.

- Your completed Python files and the console output from your run.
- `small_evaluation.json` with your manual scores, `bertscore_evaluation.json`, and `dpo_preferences.json`.
- The results table and short comparison from Step 6.

If you changed settings or a stage did not finish, add a short note so we can interpret your results. Submit model checkpoints only if we ask for them.

## Step 0: Preliminaries

Copy the files in `/data/courses/2025_dat450_dit247/assignments/a5/` into your working directory.

The OLMo model and dataset are already on Minerva. The launchers use an Apptainer image so training and inference run with the same Python packages. Build and test the image once from the folder containing `pa5.def`.

```bash
apptainer build pa5.sif pa5.def
apptainer test pa5.sif
```

Submit jobs from the `student/` folder. The scripts look for `pa5.sif` one folder up. If your image has a different name, set `PA5_IMAGE` when you submit the job. For example, use `PA5_IMAGE=../my-pa5.sif sbatch run.sh --output-dir outputs/final`.

The image installs `bert-score` for Step 6. That package uses another model, `roberta-large`, to compare answers. It downloads the model and its tokenizer the first time it needs them. The container can read the Hugging Face cache in your home directory. If you set `HF_HOME`, use a path under your home directory or `/data`.

We use a cleaned copy of [Alpaca dataset](https://huggingface.co/datasets/tatsu-lab/alpaca). Each example has an `instruction`, an optional `input`, and an example answer in `output`.

To look at the course copy on Minerva, load it with the path from `main.py`.

```python
from datasets import load_dataset

alpaca_dataset = load_dataset(
    "/data/courses/2025_dat450_dit247/datasets/alpaca-cleaned"
)
```

We use a small part of Alpaca to keep training time manageable. Use **2,000 training examples and 200 held-out examples with seed 101** (`SEED=101`). The held-out examples let us evaluate on data the model did not train on.

The model is **OLMo-2-0425-1B**, available at `/data/courses/2025_dat450_dit247/models/OLMo-2-0425-1B`. The dataset and model paths are set in `main.py`.

There are **nine programming tasks**. Search for `TODO[student]` in these files.

- `data_utils.py` has three tasks for formatting, tokenisation, and padding.
- `lora.py` has four tasks for building and applying LoRA.
- `dpo.py` has two tasks for making preference pairs and computing the DPO loss.

The rest of the scripts handle loading, training, evaluation, and saving. We also provide the training loops.

## Step 1: Preparing instruction-response examples

The model reads the prompt and then learns to predict the answer. In this step you will turn one Alpaca row into that prompt and answer, mark which tokens contribute to the loss, and put examples into batches.

`main.py` loads and splits the data. It removes rows with empty outputs and keeps similar proportions of examples with and without extra input in both splits.

### 1.1 Building the prompt

Follow this example through the next two tasks.

```text
instruction: Translate into Swedish
input:       Good morning
output:      God morgon
```

Complete `build_prompt()` in `data_utils.py`. Return the formatted text in `prompt` and the original `output` in `answer`.

For the translation example, `prompt` contains the formatted instruction and input and ends where the model should start answering.

```text
Below is an instruction that describes a task, paired with an input that provides further context.
Write a response that appropriately completes the request.

### Instruction:
Translate into Swedish

### Input:
Good morning

### Response:
```

The separate `answer` is “God morgon”. During generation, the output field is empty. If you change the templates in `main.py`, use the same format for training and inference with all four models.

<details markdown="1">
<summary>Hint for choosing the prompt template</summary>

Use the template with an input section when the input contains text. Use the other template for missing, empty, or whitespace-only input.

</details>

### 1.2 Tokenisation and masking

Complete `tokenize_helper()`. A tokenizer splits text into pieces called tokens and gives each piece a numeric ID. The prompt tokens stay in `input_ids` so the model can read them. In `labels`, mark those positions with `-100` so PyTorch skips them when computing the loss. The answer labels give the model the token IDs it should learn to predict, including the end-of-sequence (EOS) token that tells it when to stop. [PyTorch loss documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.modules.loss.CrossEntropyLoss.html)

The translation example now has prompt token IDs `P1` to `Pn` and answer token IDs `A1` to `Am`. The letters are placeholders for the actual IDs.

```text
input_ids:      [  P1, ...,   Pn, A1, ..., Am, EOS]
attention_mask: [   1, ...,    1,  1, ...,  1,   1]
labels:         [-100, ..., -100, A1, ..., Am, EOS]
```

<details markdown="1">
<summary>Hints for tokenising, truncating, and masking</summary>

1. Tokenize the prompt and answer separately with `add_special_tokens=False`. Put one space before the answer when you tokenize it.
2. Remove any trailing EOS IDs from the answer. Return `{"input_ids": [], "attention_mask": [], "labels": []}` if the prompt or answer is blank, either part has no tokens left, or the prompt already uses `max_length` tokens or more. The provided code filters out these examples.
3. Append one EOS to the answer IDs. Join the prompt and answer IDs and keep the first `max_length` tokens. Adding EOS before truncation lets it disappear when the answer is cut short.
4. Make `attention_mask` a list of ones with the same length as `input_ids`. Copy `input_ids` into `labels` and use a loop to put `-100` at each prompt position. The model lines up each label with the prediction made one position earlier. It does this shift for you.

</details>

When you submit the job in Step 5, the script prints one training example under **Sample with prompt** before training starts. In the job log, you can see the original dataset fields, the formatted prompt and answer, and the token IDs and labels for that same example. **First answer token index** is the position where the answer begins and the labels start matching the token IDs.

### 1.3 Putting examples into batches

Complete `create_data_collator()`. Examples in a batch can have different lengths. To stack them into tensors, add values on the right of each shorter example until all rows match the longest one.

<details markdown="1">
<summary>Hints for padding a batch</summary>

The code already converts each row to `torch.long` tensors. Use a loop over the input tensors to find `max_len`. Then complete `pad_to_max()`. Loop over the tensors, append the missing values with `torch.full()` and `torch.cat()`, and use `torch.stack()` to make a tensor of shape `(batch_size, max_len)`. Keep each tensor's dtype and device.

</details>

For example, if the translation row needs one more position, add `tokenizer.pad_token_id` to its input IDs, `0` to its attention mask, and `-100` to its labels. An attention value of `0` hides the padding from the model, and a label of `-100` skips it in the loss. PAD and EOS can share a token ID.

## Step 2: Looking at the pretrained model

Start by seeing what OLMo can do before fine-tuning. If you ask it to return only the revised meeting date, does it give just the date or write a whole sentence? Keep its answers to compare with the fine-tuned models.

The provided code measures two things. It computes loss by checking how well the model predicts the reference answers in the held-out Alpaca examples. It also gives the model the prompts on their own and records the answers it generates. You will look at both in Step 6.

If you like, choose two or three instructions of your own and try them with the pretrained model. Use the commands under **Trying the saved models** to try the same instructions after fine-tuning.

## Step 3: Full fine-tuning

The script loads a fresh copy of the pretrained model and trains all its parameters using the examples and collator from Step 1. The model reads the prompt and reference answer, and the labels tell it which tokens contribute to the loss. For example, when the prompt asks for a translation, training rewards the model for predicting the translation tokens. The instruction still gives the model the context it needs.

We provide training and saving code. If you try other settings later, explain what changed and keep conditions comparable across full SFT and LoRA.

Look again at the same evaluation prompts. Which answers changed? If a response gives the right information, does it also follow the requested format?

## Step 4: Fine-tuning with LoRA

LoRA stands for Low-Rank Adaptation. The script starts from the same pretrained weights as full SFT. The original weights stay fixed. In each selected layer, a small adapter learns an update to add to the original output. You will implement four functions in `lora.py`. [LoRA paper](https://arxiv.org/abs/2106.09685)

### 4.1 Initializing the LoRA layer

Complete `LoRA.__init__()`. The adapter uses two small linear layers. For example, with 64 input features, rank 8 and 48 output features, the adapter maps 64 to 8 to 48. A smaller rank gives the two layers fewer parameters.

<details markdown="1">
<summary>Hints for initialising the adapter</summary>

Create two bias-free linear layers named `self.A` and `self.B`. `A` maps `in_features` to `rank`, and `B` maps `rank` to `out_features`. Match the device and dtype of the original weight. Initialize `A` from a normal distribution with mean 0 and standard deviation 0.01, and initialize `B` to zeros. Save `alpha / rank` as `self.scaling`.

</details>

### 4.2 Computing the forward pass

Complete `LoRA.forward()`. Give the same input `x` to the original layer and to `A`. Pass `A`'s output to `B`, then scale the update and add it to the original output.

```text
y = pretrained(x) + scaling * B(A(x))
```

Think about what the wrapped layer returns before training, when `B` is all zeros. The output should match the original layer's output.

### 4.3 Selecting the target layers

Complete `extract_lora_targets()`. In each Transformer block, the attention layer has several linear layers. We will adapt two of them, the query and value projections. For example, `model.layers.0.self_attn.q_proj` is the query projection in the first block. OLMo-2-0425-1B has 16 blocks, so your dictionary should contain 32 layers.

<details markdown="1">
<summary>Hint for finding the target layers</summary>

Use `model.named_modules()` and make a dictionary from full module names to their original layers. Look inside `self_attn` for `nn.Linear` modules whose last name component is `q_proj` or `v_proj`.

</details>

### 4.4 Applying LoRA to the model

Complete `apply_lora()` to freeze the model's original weights and add adapters to the target layers.

<details markdown="1">
<summary>Hints for adding the adapters</summary>

Freeze the existing parameters by setting `requires_grad` to `False` before you create the adapters. Find the target layers with `extract_lora_targets()` and raise `ValueError` if the dictionary is empty. Wrap each target in a `LoRA` layer, then use the provided `replace_layers()` to put the wrapped layers back at their original names. Return the modified model.

</details>

What do you expect to happen to the number of trainable parameters when the original weights are frozen and only the new adapters can change? Compare your prediction with the counts printed for full SFT and LoRA. The provided `num_trainable_parameters()` helper counts the parameters that can be updated.

### 4.5 Learning from preferences

SFT learns from an example answer. Direct Preference Optimization (DPO) learns from two answers to the same prompt, one chosen and one rejected. We start from the adapter trained with LoRA SFT and record its scores before updating it. Those starting scores give us a fixed point of comparison. [DPO paper](https://arxiv.org/abs/2305.18290).

We will compare the sampled answers to the original Alpaca answer. To give them room to cover the whole answer, the provided code uses training examples whose full reference fits within the generation limit for their prompt. It prints how many fit and uses the run's seed to select up to 100 of them. The LoRA SFT model then samples three answers per prompt. Sampling at temperature 0.8 lets it try different answers to the same prompt.

Each prompt's three candidates share a token limit. It is up to 128 new tokens by default. A 430-token prompt leaves room for 81 new tokens out of 512 after allowing one token for the end of the answer. The model can stop early at the end-of-sequence (EOS) token or reach the limit mid-sentence.

**Choose a pair.** Complete `build_preference_pairs(examples)` in `dpo.py`. Choose the answers with the highest and lowest word overlap scores for each prompt.

<details markdown="1">
<summary>Hints for building preference pairs</summary>

1. For each example, read its sampled `candidates` and its full original Alpaca answer, `reference`. Skip blank answers and duplicates. For the duplicate check, ignore capitalisation and repeated whitespace.
2. Score each remaining candidate with the provided `answer_overlap()` helper. It counts case-insensitive alphanumeric words and computes F1 as twice the number of matching words divided by the total number of words in the candidate and reference. If a word appears three times in one answer and once in the other, it counts as one match.
3. Keep the highest-scoring answer as `chosen` and the lowest-scoring answer as `rejected`. Save the scores as `chosen_score` and `rejected_score`. If several candidates share the highest or lowest score, use the first sampled candidate at that end. Skip examples with fewer than two usable candidates or with equal highest and lowest scores.
4. Return a list with one record per pair. Each record keeps `example_id`, `instruction`, `input`, the formatted `prompt` and `reference` from the example, plus the four new fields.

</details>

Suppose the instruction is “Return only the day of the week”, the input is “The library reopens on Monday”, and the reference is “Monday”.

| Sampled answer | Word-overlap F1 | Pair label |
| --- | ---: | --- |
| Monday | 1.00 | Chosen |
| The library reopens on Monday. | 0.33 | |
| Tuesday | 0.00 | Rejected |

The score depends on the lengths of both answers. Even if all 20 words in a candidate match a 100-word reference, its F1 is about 0.33. A good paraphrase can also use different words. When you read a pair, ask whether the chosen answer is better or whether it just shares more words with the reference.

**Compute the loss.** Complete `dpo_loss(chosen_logps, rejected_logps, ref_chosen_logps, ref_rejected_logps, beta)` in `dpo.py` using Equation 7 of the DPO paper. The inputs are model scores for the answers, computed by adding the log probabilities of their tokens. For each pair, you get a score for each answer from the current model and from the starting model.

<details markdown="1">
<summary>Hints for computing the DPO loss</summary>

1. Find each model's preference gap by subtracting the rejected score from the chosen score.
2. Subtract the fixed reference gap from the current model's gap and multiply the result by `beta`.
3. Use `-F.logsigmoid(...)` to turn each difference into a loss. Return the mean loss over the pairs.

</details>

If the reference gap is 1 and the current gap starts at 1, their difference is zero and the loss for that pair is `log(2)`. If the current gap grows to 2, the difference is 1 and the loss goes down. The current model has increased its preference for the chosen answer relative to where it started.

## Step 5: Running the comparison

Once you have completed the TODOs, open `run.sh`. Fill in `SEED`, `MAX_TRAIN_SAMPLES`, and `MAX_TEST_SAMPLES` using the values from Step 0. Using the same seed keeps the split the same when the data and sample counts stay the same.

Look at the command near the end of `run.sh`. It runs `main.py` inside the Apptainer container and passes in the settings you just filled in. For example, `MAX_TRAIN_SAMPLES` is the value for `--max-train-samples`. You can pass a different value after `sbatch run.sh` to change the setting for a single job.

On Minerva, submit your job from `student/`.

```bash
sbatch run.sh --output-dir outputs/final
```

The script first evaluates the pretrained model. It then trains and evaluates full SFT and LoRA SFT, each starting from the same pretrained weights and using the same data. Finally, it continues training the LoRA adapter with DPO and evaluates it again. This gives us four sets of answers to compare. The job log also shows how many parameters each method trains and how long it takes.

## Step 6: Evaluating and discussing the responses

Held-out loss tells us how well each model predicts the next token of the reference answer on examples set aside for testing. What happens when we give the model a prompt and let it write its own answer? We'll look at its answers in two ways.

**BERTScore.** After filtering, the script uses the run's seed to pick up to 30 held-out Alpaca prompts. All four models answer the same prompts. For each prompt, BERTScore compares the answer the model wrote with the original Alpaca answer. It can give a high score to two answers that say similar things in different words. It can also give a high score to an answer that gets a fact wrong or misses an instruction. The final table shows the average similarity as mean BERTScore F1. The file `bertscore_evaluation.json` contains the selected examples, generated answers, full reference answers, scores, and scoring settings. [BERTScore (Zhang et al., ICLR 2020)](https://arxiv.org/abs/1904.09675)

**Twelve shared tasks.** Six tasks ask the model to give a short answer, such as a label or a date. The script checks for an exact match after ignoring differences in capitalization and spacing. Extra words or punctuation can make an answer fail the check. The other six tasks ask for a summary or a rewrite. You'll read those answers to see whether they kept the important facts and followed instructions about things like length, tone, or format.

Open `small_evaluation.json` in the output folder. The model's answer is under `prediction`. For each summary or rewrite, use the checklist under `rubric` to decide what the answer did well and what it missed.

- **0** if the answer fails or is mostly incorrect.
- **1** if the answer partly succeeds and has an important omission or error.
- **2** if the answer meets the requirements.

One task asks the model to summarise this announcement in one sentence.

> Because heavy rain is forecast for Tuesday, the science fair has moved to Thursday. It will be in the library at 3 pm. Entry is free.

When you score an answer, check whether it says why the fair moved, gives the new day, time, and place, and mentions that entry is free.

- **0** for “The science fair has been cancelled.”
- **1** for “Because heavy rain is forecast, the science fair has moved to Thursday at 3 pm in the library.” It gives the reason, day, time, and place in one sentence. It leaves out that entry is free.
- **2** for “Because of forecast heavy rain, the science fair will now take place in the library on Thursday at 3 pm with free entry.” It keeps all the required details in one sentence.

Replace `null` with your score in `manual_score` for each of the six summaries or rewrites per model. You'll enter 24 scores in total. Leave the automatically checked answers as they are.

### Report your results

Fill in one row for each model. Copy `eval_loss` and `bertscore_f1` from the final table in the job log.

| Model | Held-out loss | Mean BERTScore F1 | Short-answer checks / 6 | Manual score / 12 |
| --- | ---: | ---: | ---: | ---: |
| Pretrained | | | | |
| Full SFT | | | | |
| LoRA SFT | | | | |
| LoRA SFT + DPO | | | | |

Pick one summary or rewrite and quote the answers from LoRA SFT and LoRA SFT + DPO. In 3-5 sentences, explain how you scored the two answers using the checklist. What do you learn from reading these answers alongside the mean BERTScore F1 for the two models?

### Trying the saved models

You can try your own instructions again after training. Run `inference.sh` from `student/`. Its default is to use the pretrained model.

```bash
sbatch inference.sh "Explain overfitting in two sentences."
```

To give the same instruction to the full SFT model, point the script to the saved model.

```bash
sbatch inference.sh \
  --model-path outputs/final/trainer_sft_baseline/finetuned_sft_baseline.model \
  "Explain overfitting in two sentences."
```

LoRA saves the adapter. The script loads it on top of the original pretrained model. Use the LoRA SFT adapter for this run.

```bash
sbatch inference.sh \
  --adapter-path outputs/final/trainer_lora_lora8_sft/finetuned_sft_lora_lora8_sft.model/lora_state_dict.pt \
  "Explain overfitting in two sentences."
```

Then try the adapter after DPO.

```bash
sbatch inference.sh \
  --adapter-path outputs/final/trainer_lora_dpo/lora_state_dict.pt \
  "Explain overfitting in two sentences."
```

If you changed the output folder or LoRA rank, use the checkpoint path printed by your run.

### Acknowledgements

This assignment builds on a previous version by Marco Kuhlmann and Mehrdad Farahani.
