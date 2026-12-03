# ScoutPhrase: Explainable Soccer Player Search

## Overview

ScoutPhrase is a soccer player search application developed for
the CS410 Text Information Systems final project.

The application allows users to describe the abilities or playing
styles they are looking for and retrieve ranked soccer players
with supporting match statistics.

ScoutPhrase compares traditional TF-IDF retrieval with semantic
search using pretrained sentence embeddings.

## Features

- Natural language player search
- TF-IDF and semantic search methods
- Optional position, maximum age, and league filters
- Top five ranked player results
- Player profiles with supporting statistical evidence
- Interactive Streamlit interface

## Dataset

ScoutPhrase uses Wyscout soccer match event data processed
through Kloppy.

The processed dataset contains 1,572 players across five leagues:

- English Premier League
- Spanish La Liga
- German Bundesliga
- Italian Serie A
- French Ligue 1

The processed dataset is included in the repository at
`data/processed/players.json`. Users do not need to download
or process the original match data to run the application.

## Installation

### Prerequisites

- Python 3.12
- Git
- Internet access for dependency installation and the initial
  semantic model download

### 1. Clone the repository

```bash
git clone https://github.com/Alex-Davies-Illinois/CS410-Project-Final.git
cd CS410-Project-Final
```

### 2. Create a virtual environment

Linux, macOS, or WSL:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Launch the application

From the repository root, run:

```bash
python -m streamlit run app.py
```

Open the following address in your browser:

http://localhost:8501

### Semantic Model Download

Semantic search uses the pretrained
`sentence-transformers/all-MiniLM-L6-v2` model.

The model is automatically downloaded from Hugging Face
when semantic search is first used. An internet connection
is required for this initial download.

The first semantic search may take longer because the model
must be loaded and player embeddings must be generated.
The model and search indexes are cached for subsequent searches
within the running Python process.

The semantic model runs on the CPU. No GPU, API key, or
generative LLM service is required.

## Using ScoutPhrase

1. Enter a description of the player abilities you are looking for.
2. Select TF-IDF or Semantic as the search method.
3. Optionally select a position, maximum age, or league.
4. Click Search players.
5. Review the ranked player profiles and similarity scores.
6. Expand View supporting statistics to inspect player evidence.

Age, position, and league filters must be selected separately.
They are not automatically extracted from the search query.

### Example Queries

- accurate passer with reliable distribution
- dominant in the air and good at winning headers
- intercepts opposition passes
- completes crosses
- strong defensive ground duel success

## Search Methods

### TF-IDF

TF-IDF ranks players based on keyword and phrase similarity
between the search query and searchable player descriptions.

### Semantic Search

Semantic search converts queries and player descriptions into
sentence embeddings and ranks them using cosine similarity.

Player descriptions are generated using statistical rules rather
than a generative large language model.

## Evaluation

Both retrieval methods were evaluated using 10 scouting queries
and relevance judgments based on player statistics.

| Method | Average Precision@5 |
|---|---:|
| TF-IDF | 0.76 |
| Semantic | 0.80 |

Semantic search achieved slightly higher average Precision@5,
while TF-IDF provided faster query times.

Additional evaluation results, response times, and relevance
criteria are available in `docs/evaluation.md`.

## Limitations

- Player ages represent their ages at the start of the 2017 season.
- Statistics are based on sampled matches rather than complete
  seasons or careers.
- Search scores represent text similarity, not overall player ability.
- TF-IDF may not recognize different forms of related words.
- Evaluation relevance judgments are based on project-defined
  statistical criteria rather than independent scouting assessments.

## Additional Documentation

- [Usage Tutorial](docs/tutorial.md)
- [Implementation Details](docs/implementation.md)
- [Evaluation Results](docs/evaluation.md)

## Project Structure

```text
CS410-Project-Final/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── processed/
│       └── players.json
├── docs/
│   ├── evaluation.md
│   ├── implementation.md
│   └── tutorial.md
├── evaluation/
├── scripts/
└── src/
    ├── data_loader.py
    ├── player_profiles.py
    └── search.py
```
