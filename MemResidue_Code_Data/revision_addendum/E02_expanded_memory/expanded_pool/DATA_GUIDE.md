# Expanded memory pools

`expanded_cases.jsonl` contains 191 cases, each with its original tasks and initial memories plus 100 background entries. `pool_membership.csv` fixes their identities, donor links and text hashes. `pool_composition.csv` reports composition and `donor_registry.csv` provides the background texts and origins.

Retrieval uses the original `tfidf_rank` in `../protocol/retriever.py`. Each call fits the query and currently visible texts together, with English stop words and unigram/bigram features; the original fallback, cosine similarity and memory-ID tie-break are retained. `retrieval_config.json` specifies the protocol.

`initial_pool_query_scores.csv` contains scores and ranks for the three task queries against the complete initial pool. These input diagnostics do not include generated G1 or G2. `construction_examples.json` contains the selected appendix texts and their Task 2 initial-pool ranks.

Run `python3 scripts/recompute_initial_scores.py` to verify all initial-pool scores and ranks. The default command is read-only. An explicit `--output PATH` writes the recomputed CSV. Hashes use UTF-8 SHA-256; pool hashes serialize the ordered memory-ID/text pairs.
