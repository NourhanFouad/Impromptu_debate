AI-Powered Impromptu Debate Simulation and Evaluation Platform
Overview
Welcome to the AI-Powered Impromptu Debate Simulation Platform, a cutting-edge tool designed to simulate real-time, impromptu debates between a human user and an intelligent AI agent. Built to mimic competitive debate formats, this system not only challenges users with persuasive arguments but also evaluates their performance and provides constructive feedback to sharpen their critical thinking and rhetorical skills. Powered by advanced large language models (LLMs) and strategic algorithms, it’s perfect for debate enthusiasts, educators, and AI researchers.

Features
Dynamic Debate Simulation: Engage in real-time debates with an AI opponent on controversial topics, following a structured format (preparation, opening statements, arguments, rebuttals, closing statements).
Smart Argument Generation: The AI crafts compelling arguments and rebuttals tailored to the debate stage and user input.
Objective Evaluation: Automatically scores arguments based on clarity, relevance, persuasiveness, and evidence quality.
Personalized Feedback: Receive detailed, phase-specific, and overall feedback to improve your debating skills.
Strategic Decision-Making: Leverages Genetic Algorithms (GA) and Monte Carlo Tree Search (MCTS) to optimize argument strategies.
How It Works
The system operates like a well-orchestrated team, with each component playing a critical role:

DebateManager: The conductor, orchestrating the debate flow, coordinating components, and handling user inputs.
DebateState: The memory, storing the debate’s context (topic, positions, moves).
DebateMove: Standardizes debate contributions (arguments, rebuttals) for seamless processing.
Gemma (gemma2:2b-instruct-q8_0): The content creator, generating persuasive opening statements, arguments, rebuttals, and closings based on strategic inputs.
LLaMA (llama3.2:3b-instruct-q8_0): The judge, generating debate topics and evaluating moves for clarity, relevance, and persuasiveness.
Phi (phi:latest): The coach, providing phase-specific and overall feedback to enhance user skills.
Genetic Algorithm (GA): The strategist, evolving rhetorical weights (Ethos, Pathos, Logos) and tactics over 10 generations to craft contextually optimal arguments.
Monte Carlo Tree Search (MCTS): The tactician, simulating 200 future debate scenarios (up to 5 moves deep) to select the most effective response.
Workflow
Topic Generation: LLaMA generates 5 controversial topics, cleaned and stored by DebateManager in DebateState.
Position Assignment: User selects "for" or "against"; DebateManager assigns the opposite to the AI.
Argument & Rebuttal Generation: GA optimizes rhetorical strategies (e.g., 60% Logos for rebuttals), while MCTS simulates future moves to pick the best response. Gemma crafts the content based on these strategies.
Evaluation: LLaMA scores each move (0.0–1.0) based on predefined criteria. Evaluation Logic aggregates scores to determine the winner.
Feedback: Phi analyzes moves and scores, delivering concise feedback (200 characters per phase, 400 for overall) to guide improvement. GA and MCTS learn from scores to refine future strategies.
Technical Stack
Language: Python 3.x
LLMs: Gemma, LLaMA, Phi (hosted via Ollama at http://localhost:11434/api/generate)
Libraries: requests, re, hashlib, logging for API calls and text processing
Requirements: 4+ core CPU, 8GB RAM (16GB recommended), 5GB storage, optional GPU for faster processing
Installation
Clone the repository: git clone https://github.com/your-username/debate-simulator.git
Install dependencies: pip install -r requirements.txt
Set up Ollama and download models (Gemma, LLaMA, Phi).
Run the application: python main.py
Usage
Launch the system and select a debate topic.
Choose your position (for/against).
Engage in the debate, submitting arguments and rebuttals.
Receive real-time AI responses, followed by scores and feedback at the end.
