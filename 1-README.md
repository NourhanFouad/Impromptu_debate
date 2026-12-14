# Impromptu debate with an LLM

A debate partner that argues a position against you and then scores how you did. It runs on your machine through Ollama, with a separate model for each job: one writes the arguments, one judges them, one writes the feedback.

## What it does

- Generates five debate topics; you pick one and choose for or against.
- Runs a structured debate: preparation, opening statement, arguments, rebuttals, closing statement.
- Picks its next move with a genetic algorithm over rhetorical weights (ethos, pathos, logos) and Monte Carlo tree search over possible replies.
- Scores each of your moves for clarity, relevance, persuasiveness and evidence, then gives feedback per phase and for the debate as a whole.

## Requirements

- Python 3.10+ and [Ollama](https://ollama.com) running on `http://localhost:11434`
- Models: `gemma2:2b-instruct-q8_0` (arguments), `llama3.2:3b-instruct-q8_0` (topics and judging), `phi:latest` (feedback)
- 8 GB RAM (16 GB recommended), about 5 GB of disk for the models

## Run it

```bash
git clone https://github.com/NourhanFouad/Impromptu_debate.git
cd Impromptu_debate
pip install -r requirements.txt
ollama pull gemma2:2b-instruct-q8_0
ollama pull llama3.2:3b-instruct-q8_0
ollama pull phi:latest
ollama serve
python main.py
```

## How it fits together

- `DebateManager` runs the debate and talks to the models.
- `DebateState` holds the topic, positions and moves.
- `DebateMove` is one contribution, argument or rebuttal.
- The genetic algorithm evolves strategy weights between moves; the tree search simulates the next few exchanges before answering.

## Notes

Everything runs locally, so it needs the models pulled before the first debate and no API key.
