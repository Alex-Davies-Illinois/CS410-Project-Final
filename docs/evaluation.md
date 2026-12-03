# Evaluation

We tested TF-IDF and semantic search with 10 queries covering passing,
aerial duels, ground defending, interceptions, shooting, through balls,
and crossing. Some queries also used position, age, or league filters.

For each query, we checked the top five results from both methods against
the player statistics. Each unique query and player pair received a
relevance label of 1 or 0 in evaluation/relevance.csv.

## Relevance criteria

We used these rules to decide whether a result matched the query:

- Accurate passing required at least 30 attempted passes and 85% completion.
- Aerial ability required at least 10 aerial duels attempted and 60% won.
- Ground defending required at least 10 defending duels attempted and 60% won.
- Interceptions required at least one recorded interception.
- Shooting required at least one shot on target.
- Through balls required at least one completed smart or through pass.
- Crossing required at least one completed cross.
- Players also had to meet any filters included in the query settings.

## Results

| Method | Average Precision@5 | Average query time |
|---|---:|---:|
| TF-IDF | 0.76 | 1.02 ms |
| Semantic | 0.80 | 5.38 ms |

Precision@5 counts how many of the first five results are relevant and
divides that number by five. We warmed up each method before measuring
query time, so these times exclude model loading and index preparation.

Semantic search scored slightly higher overall, while TF-IDF was faster.
Semantic search did better on the interception query, and TF-IDF did better
on the through ball query. Both struggled with the alternate passing
description about keeping possession.

## Limitations

We tested a small set of queries using statistics from sampled matches.
The relevance rules were chosen for this project, and some of the same
rules are used to build the searchable descriptions. These scores show
how well the results match our rules rather than independent scouting
judgments.

Our processed data groups smart passes and through balls together.
A recorded action provides evidence from the available matches, but it
does not establish a player's overall ability. Query times came from
one local run and may vary on other machines.