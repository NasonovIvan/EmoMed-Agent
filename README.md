# EmoMed-Agent
EmoMed Agnet - a multimodal medical consultation agent that adapts its responses based on users' emotional states while maintaining clinical accuracy.

---

This project implements a medical support agent capable of providing information with or without considering the user's emotional state. It leverages large language models (LLMs) and external tools for internet and medical database searches. The project includes an evaluation framework to compare the performance of agents with and without emotional awareness.

## Project Structure

```
emomed_project/
├── src/
│   ├── __init__.py
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── main_agent.py # main agent logic
│   │   └── emotion_detector.py # emotion detection logic
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── internet_search.py # search_internet
│   │   └── medical_search.py # search_medical
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── evaluator.py # AgentEvaluator class
│   └── utils/
│   │   ├── __init__.py
│   │   └── image_handler.py # image handling utilities
├── main.py # The main entry point script
├── requirements.txt # Lists dependencies
├── .env.example # Example .env file
└── README.md # Project description
```

### Description of Scripts

- `src/agents/main_agent.py`: Contains the core logic for the medical support agents. It includes functions for generating responses (`generate_response`) and the main entry points for agents with and without emotional awareness (`medical_support_agent_with_emotion`, `medical_support_agent_without_emotion`). It orchestrates the use of tools and emotion detection.
- `src/agents/emotion_detector.py`: Implements the logic to detect user emotions from text and images using an LLM.
- `src/tools/internet_search.py`: Provides the `search_internet` function, which uses the Tavily API to search the web.
- `src/tools/medical_search.py`: Provides the `search_medical` function, which uses the MediSearch API to search medical databases.
- `src/evaluation/evaluator.py`: Contains the `AgentEvaluator` class, which defines various metrics (factual accuracy, empathy, safety, etc.) and methods to run evaluations on the agents.
- `src/utils/image_handler.py`: Contains utility functions for processing PIL Images, specifically converting them to base64 strings for LLM input.
- `main.py`: The main script to run the project. It can be used to invoke the agents directly or run the evaluation framework.
- `requirements.txt`: Lists all Python dependencies required for the project.
- `.env.example`: An example file showing the required environment variables (API keys). You should create a `.env` file based on this.

## Setup

1.  Clone the repository.
2.  Create a virtual environment: `uv venv`
3.  Activate the virtual environment: `source .venv/bin/activate` (Linux/Mac) or `.venv\Scripts\activate` (Windows).
4.  Install dependencies: `uv add -r requirements.txt`
5.  Copy `.env.example` to `.env`: `cp .env.example .env`
6.  Add your API keys to the `.env` file.

## Usage

Run the main script: `uv run main.py`