# Local language model vs Claude API

Code and data for our course paper "Local Language Model or Claude API: The Cost of a Correct Answer on a Home Computer" (Artem Matyrin and Andrii Popov, Vistula University, Architecture of Computers, Winter 2026/2027).

We gave the first 200 GSM8K math problems to a local model (qwen3:8b in Ollama on an RTX 4070) and to Claude Haiku 5.5 and Claude Sonnet 5.5 through the API. All models got the same prompt and the same answer check. For every task we saved whether the answer was correct, the number of tokens, the time, the API cost and the power of the graphics card. From this we calculated the cost of one correct answer and the number of tasks per day at which a local computer becomes cheaper.

The program is in `src/llmcost` and the tests are in `tests`. The settings are in `config.toml` and the API prices in `prices.toml`. The measurements are in the `results` folder: `results.csv` has one line per task and model, `raw.jsonl` has the full answers of the models, and `summary.csv` and `breakeven.csv` are the tables used in the paper. The script that makes the figures is `paper/make_figures.py`.

To repeat the run you need Python 3.12 or newer, an NVIDIA graphics card, Ollama with qwen3:8b and an Anthropic API key in a `.env` file (see `.env.example`). Then run:

```
python -m venv .venv
.venv\Scripts\pip install -e ".[dev]" matplotlib==3.11.2 python-docx==1.2.0
ollama pull qwen3:8b
powershell -ExecutionPolicy Bypass -File scripts\run_windows.ps1 -Limit 200
.venv\Scripts\python paper\make_figures.py
```

On Windows it is better to clone the repository into a short folder path such as `C:\llmcost`, because some installed packages have very long file names. The GSM8K problems are downloaded automatically the first time. The `results` folder already holds our run, and the program skips tasks that are already there, so to measure everything again first rename or move that folder. Claude 5.5 models do not allow changing the temperature, so only the local model runs at temperature 0. The energy is measured for the graphics card only.
