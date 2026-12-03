# ScoutPhrase Usage Tutorial

## 1. Getting Started

Follow the installation instructions in the main README.

Launch the application from the repository root:

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## 2. Performing a Basic Search

Enter a natural language description of the abilities
you are looking for in a soccer player.

For example:

> accurate passer with reliable distribution

Select TF-IDF as the search method, leave all filters
set to Any, and click Search players.

ScoutPhrase returns up to five players ranked by
their similarity to the search query.

## 3. Comparing Search Methods

ScoutPhrase provides two retrieval methods:

- TF-IDF: Matches keywords and phrases in player descriptions.
- Semantic: Matches descriptions using pretrained sentence
  embeddings to capture similarities in meaning.

Try the following query using both methods:

> dominant in the air and good at winning headers

Compare the returned players, their rankings, and their
supporting statistics.

The first semantic search may take longer because the
pretrained model must be downloaded if it is not already
cached, loaded, and used to generate player embeddings.

### Understanding Keyword Limitations

Try searching for:

> passing

TF-IDF may return no results because it relies on matching
words in the searchable descriptions.

Try changing the query to:

> passer

Alternatively, switch to Semantic search to explore
meaning-based retrieval.

## 4. Applying Player Filters

Filters allow users to narrow their search to eligible players
before the results are ranked.

The available filters are:

- Position
- Maximum age
- League

### Example: Finding Young Midfielders

Use the following settings:

- Query: accurate passing and reliable distribution
- Position: Midfielder
- Maximum age: 23
- League: Any

Click Search players.

The returned players should be midfielders who were
23 years old or younger at the start of the 2017 season.

### Example: Finding Players in a Specific League

Use the following settings:

- Query: completes crosses
- Position: Any
- Maximum age: Any
- League: German Bundesliga

Click Search players.

The returned players should belong to the German Bundesliga.

Filters must be selected separately. ScoutPhrase does not
automatically extract age, position, or league constraints
from the query text.

## 5. Understanding Search Results

Each search result displays:

- Player rank and name
- Position
- Age at the start of the 2017 season
- League
- Search similarity score
- Player profile description

Higher similarity scores indicate a closer match to the
search query within the selected retrieval method.

Similarity scores do not represent overall player ability
or the probability that a player is relevant.

Scores from different retrieval methods should not be
directly compared as equivalent measurements.

## 6. Reviewing Supporting Statistics

Click View supporting statistics underneath a player profile
to inspect the evidence supporting the description.

Available statistics include:

- Pass completion percentage
- Passes completed and attempted
- Aerial duel success percentage
- Aerial duels won and attempted
- Defensive ground duels won and attempted
- Crosses completed
- Smart or through passes completed
- Shots on target
- Goals
- Interceptions
- Ball recoveries
- Clearances
- Matches sampled

A percentage displayed as N/A indicates that the rate
is unavailable, such as when no attempts were recorded.

Attempt counts and the number of sampled matches provide
important context when interpreting player performance.

## 7. Handling Empty Queries and No Results

If the search box is empty, ScoutPhrase displays a warning
asking the user to enter a player description.

If no matching players are found, users can:

- Try different keywords.
- Switch between TF-IDF and Semantic search.
- Remove or adjust selected filters.

## 8. Important Limitations

ScoutPhrase uses historical Wyscout match event data.
Player ages and statistics do not represent current
player information.

Statistics are calculated from sampled matches and may
not reflect a player's performance across an entire season.

Player descriptions are generated using predefined
statistical rules, not a generative large language model.

ScoutPhrase is intended to support player discovery
and exploration rather than replace professional scouting
or comprehensive player evaluation.

## 9. Closing the Application

To stop the Streamlit application, return to the terminal
where it was launched and press Ctrl+C.
