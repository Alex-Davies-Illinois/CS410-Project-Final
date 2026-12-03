## Player search

The search code is in src/search.py and reads player records from
data/processed/players.json.

If a player's profile is empty, the code builds a description from their
recorded statistics. The displayed profile includes counts, success rates,
and the number of matches with recorded events.

Search uses a separate, shorter description containing recorded actions
and strengths that meet our statistical thresholds. Player names and
detailed numeric evidence stay out of this search text.

### Retrieval methods

TF-IDF uses scikit-learn's TfidfVectorizer with English stop words and
both individual words and pairs of consecutive words. It ranks players
using cosine similarity between the query and their searchable descriptions.

Semantic search uses the pretrained all-MiniLM-L6-v2 model through
Sentence Transformers. The model converts queries and player descriptions
into embeddings, which are compared using cosine similarity.

Both methods use the same searchable descriptions. We do not use a
generative LLM to write profiles or select players.

### Filters and results

The shared search_players function accepts method, position, max_age,
league, top_k, and data_path arguments along with the query.

Position, age, and league filters narrow the candidate players before
ranking. Age refers to the player's age at the start of the 2017 season.
Filters are passed separately rather than automatically extracted from
the query text.

Each result includes the player record, a display profile, the underlying
statistics, and a search_score. This score represents text similarity
rather than the probability that a player has a particular ability.

The model and indexes are cached while the Python process is running
so they do not need to be rebuilt for every search.