## User interface

The ScoutPhrase user interface is implemented in `app.py`
using Streamlit. It provides an interactive way to access
the search functionality without requiring users to interact
directly with the Python search module.

### Search controls

The interface loads the processed player dataset from
`data/processed/players.json` using a relative file path.

Available positions and leagues are dynamically extracted
from the player records to populate the filter options.

The search controls are grouped within a Streamlit form
so that retrieval only occurs when the user submits
a search.

Users can provide a natural language query, select a
retrieval method, and optionally filter by position,
maximum age, and league.

### Search integration

The interface imports the shared `search_players` function
from `src/search.py`.

The selected retrieval method is converted to either
`tfidf` or `semantic`, and unused filters are passed as
`None`.

The interface requests up to five ranked results using
the following function call:

```python
results = search_players(
    query=query,
    method="tfidf" if method == "TF-IDF" else "semantic",
    position=None if position == "Any" else position,
    max_age=None if max_age == "Any" else max_age,
    league=None if league == "Any" else league,
    top_k=5
)
```

This separates the presentation layer from the retrieval
implementation and allows both search methods to use
the same interface.

### Result presentation

Each returned player is displayed in a separate bordered
container containing their rank, name, position, age,
league, similarity score, and profile description.

Supporting statistics are displayed within expandable
sections to keep the interface organized while allowing
users to inspect the evidence behind each profile.

Percentage-based statistics are formatted using a helper
function. Unavailable rates are displayed as N/A rather
than incorrectly representing them as zero.

The interface also displays attempt counts and the number
of sampled matches to provide context for the statistics.

### Input validation and feedback

Empty or whitespace-only queries are detected before
calling the search function.

A loading indicator is displayed while retrieval is
in progress. If no matching players are returned, the
interface provides suggestions for modifying the query,
changing the retrieval method, or adjusting the filters.

The interface explains that similarity scores represent
text similarity rather than overall player ability and
that the statistics are based on sampled matches.

### Design considerations

The interface is designed to emphasize simplicity,
explainability, and ease of use.

Keeping the interface separate from the search implementation
allows retrieval algorithms to be maintained independently
without requiring major changes to the user interface.

The application runs locally through Streamlit and does
not require a separate database, external API key, or
generative LLM service.
