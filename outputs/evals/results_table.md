| Metric | v0 baseline (no tools) | v1 agent | v2 agent (fixed) |
|---|---|---|---|
| Claims in 12 notes | 113 | 100 | 99 |
| Claims fully supported by cited source (judge) | 88.5% | 92.0% | pending |
| **Hallucination rate** (unsupported + contradicted) | 2.7% | 3.0% | pending |
| Any error (incl. partially supported) | 11.5% | 8.0% | pending |
| …real fact, wrong chunk cited | 10 | 5 | pending |
| …content not found in any document | 3 | 3 | pending |
| Numbers found in their cited chunk | 96.8% | 99.5% | 100.0% |
| Numbers checked against gold set | 67 | 67 | 120 |
| **Numeric accuracy vs gold** | 100.0% | 100.0% | 97.5% |
| **Gold coverage** (of 96 key numbers) | 54.2% | 54.2% | 84.4% |
| Claims citing the calculator instead of a document | 0 | 4 | 0 |
| Cost per note at paid list prices (USD) | 0.01211 | 0.01433 | 0.02441 |
| Median seconds per note | 7.5 | 15.9 | 18.7 |
| Tokens per note | 27397 | 33014 | 61170 |
