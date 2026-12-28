# Prompt placebo check for two LLM tasks from "Putting Transformer Theories to the Test"

Does an LLM's score on a formal task move when only the wording or the example order of the prompt changes?
This repo runs that check on two task settings from Altabaa, Schnabel and Tomlinson,
"Putting Transformer Theories to the Test" (arXiv:2610.32104): **All** (AND of a bit string) and
**Edge Existence** (is a queried directed edge in the list). The paper's code was not found online,
so both tasks are reimplemented from the paper text (Appendix A.2.1, A.2.7, B.4, B.6). The task wording
and the system message follow the prompts printed in the paper. Items and solved examples are drawn fresh
with fixed seeds, so they are not the paper's items.

Results page: https://aarushkandukoori.github.io/prompt-placebo-check/

[![demo video](docs/video/prompt-placebo-demo-preview.gif)](https://aarushkandukoori.github.io/prompt-placebo-check/video/)

Narrated walk through the results page (57 seconds): https://aarushkandukoori.github.io/prompt-placebo-check/video/

![results](figures/robustness.png)

## Setup

- Models - Qwen2.5 Instruct 0.5B, 1.5B and 3B, 4-bit MLX builds (`mlx-community/Qwen2.5-*-Instruct-4bit`), greedy decoding, 16 new tokens.
- Items - 128 test items per setting; All at n = 16, 64, 128; Edge Existence at n = 16, 64. Three solved examples of size 12, the same for every n.
- Six prompts per item, everything else fixed:
  - `base` - the paper's system message and user prompt, examples in order 1, 2, 3
  - `sys_reword_1`, `sys_reword_2` - the system message reworded with the same meaning
  - `order_312`, `order_231` - the same three solved examples in a different order
  - `preamble` - one uninformative sentence ("Here is the next problem in this set.") before the task
- Scoring - an answer is correct only if the JSON `answer` field matches the label; unparseable answers count as wrong (none occurred). Chance is 0.5 for both tasks, so the paper's 90% normalized-accuracy bar is 95% raw accuracy.
- Statistics - Wilson 95% intervals per prompt; for each variant versus `base`, the number of answers that change, a paired bootstrap 95% interval on the accuracy change (10,000 resamples over items), and an exact McNemar test.
- Greedy decoding makes each prompt's answer deterministic, so every changed answer comes from the prompt change. A rerun of `base` on 32 items per setting with the 1.5B model gave 128 of 128 identical answers.

## Results

| Model | Task | n | Accuracy under the paper prompt | Range over the 6 prompts | Answers changed (5 variants x 128) |
|---|---|---|---|---|---|
| 3B | All | 16 / 64 / 128 | 100% / 100% / 100% | no change | 0 / 0 / 0 |
| 3B | Edge Existence | 16 | 90.6% | 89.1% to 90.6% | 26 of 640 |
| 3B | Edge Existence | 64 | 78.9% | 75.8% to 78.9% | 39 of 640 |
| 1.5B | All | 16 | 93.8% | 91.4% to 98.4% | 27 of 640 |
| 1.5B | All | 64 | 61.7% | 60.2% to 98.4% | 102 of 640 |
| 1.5B | All | 128 | 61.7% | 61.7% to 88.3% | 64 of 640 |
| 1.5B | Edge Existence | 16 / 64 | 60.2% / 50.8% | 54.7% to 63.3% / 50.8% to 57.8% | 45 / 27 of 640 |
| 0.5B | All | 16 / 64 / 128 | 75.8% / 49.2% / 58.6% | 67.2% to 82.8% / 49.2% to 56.3% / 58.6% to 59.4% | 27 / 16 / 6 of 640 |
| 0.5B | Edge Existence | 16 / 64 | 50.0% / 50.0% | 50.0% / 50.0% to 57.8% | 0 / 48 of 640 |

In plain words:

- **3B** - on Edge Existence, 20 to 25 of 128 items change answer under at least one prompt, but accuracy moves by at most 3.1 points and no exact McNemar test reaches p < 0.05. On All it is perfect and fully stable.
- **1.5B** - on All, reordering the three solved examples alone moves accuracy from 61.7% to 98.4% at n = 64 (47 answers change, McNemar p < 0.001) and from 61.7% to 88.3% at n = 128. At n = 16 and n = 64, whether the model clears the 90% normalized bar depends on which prompt it sees.
- **0.5B** - mostly gives the same answer to every item (for example always `true` on Edge Existence at n = 16), so few answers can change; low churn here means the model ignores the input, which is different from robustness.

Full numbers per prompt are in `results/table.csv` and `results/summary.json`; raw model outputs are in `results/raw/`.

## Limits

Small open models only; two of the paper's task settings; fresh items rather than the paper's items; greedy decoding rather than each provider's default sampling. The check says nothing about the expressivity theories themselves, only about how firm an LLM score is to prompt choices that leave the task unchanged.

## Run it

Apple Silicon with MLX:

    pip install -r requirements.txt
    python3 src/run.py --model mlx-community/Qwen2.5-1.5B-Instruct-4bit --tasks all edge --sizes 16 64
    python3 src/run.py --model mlx-community/Qwen2.5-1.5B-Instruct-4bit --tasks all --sizes 128
    python3 src/analyze.py
    python3 src/build_page.py

`src/tasks.py` holds the task generators, the prompts and the six conditions; swapping in another model only needs a new `--model`.

Made by Aarush Kandukoori
