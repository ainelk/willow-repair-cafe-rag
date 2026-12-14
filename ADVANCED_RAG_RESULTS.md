# Advanced RAG benchmark results

The scores count successful questions. Unsupported retrieval scores count empty contexts.

| Split and condition | Budget | Baseline | Split | Hybrid | Hybrid relative gain |
|---|---:|---:|---:|---:|---:|
| Original benchmark · all compound | 2 | 12/26 | 20/26 | 22/26 | +83.3% |
| Original benchmark · all compound | 3 | 18/26 | 23/26 | 24/26 | +33.3% |
| Original benchmark · two questions | 2 | 12/24 | 20/24 | 22/24 | +83.3% |
| Original benchmark · two questions | 3 | 17/24 | 22/24 | 23/24 | +35.3% |
| Original benchmark · three questions | 2 | 0/2 | 0/2 | 0/2 | — |
| Original benchmark · three questions | 3 | 1/2 | 1/2 | 1/2 | +0.0% |
| Original benchmark · single policy | 2 | 6/6 | 6/6 | 6/6 | +0.0% |
| Original benchmark · single policy | 3 | 6/6 | 6/6 | 6/6 | +0.0% |
| Original benchmark · unsupported | 2 | 2/6 | 1/6 | 1/6 | -50.0% |
| Original benchmark · unsupported | 3 | 2/6 | 1/6 | 1/6 | -50.0% |
| Original benchmark · known evidence in mixed requests | 2 | 3/3 | 3/3 | 3/3 | +0.0% |
| Original benchmark · known evidence in mixed requests | 3 | 3/3 | 3/3 | 3/3 | +0.0% |
| Follow-up benchmark · all compound | 2 | 6/18 | 11/18 | 12/18 | +100.0% |
| Follow-up benchmark · all compound | 3 | 8/18 | 13/18 | 15/18 | +87.5% |
| Follow-up benchmark · two questions | 2 | 6/16 | 11/16 | 12/16 | +100.0% |
| Follow-up benchmark · two questions | 3 | 8/16 | 12/16 | 14/16 | +75.0% |
| Follow-up benchmark · three questions | 2 | 0/2 | 0/2 | 0/2 | — |
| Follow-up benchmark · three questions | 3 | 0/2 | 1/2 | 1/2 | — |

## Paired comparison at K=3

- Original benchmark · 7 changed from fail to pass and 1 from pass to fail. Exact paired p = 0.0703. 95% question-bootstrap interval for the absolute change [+3.8, +42.3] points.
- Follow-up benchmark · 8 changed from fail to pass and 1 from pass to fail. Exact paired p = 0.0391. 95% question-bootstrap interval for the absolute change [+11.1, +66.7] points.

## Live local generation at K=3

| Check | Baseline | Hybrid | Verified hybrid |
|---|---:|---:|---:|
| Exact citation set | 3/6 | 6/6 | 6/6 |
| Abstention with no citations | 4/6 | 2/6 | 4/6 |
| Correct citation and explicit unanswered clause | 0/3 | 2/3 | 3/3 |
