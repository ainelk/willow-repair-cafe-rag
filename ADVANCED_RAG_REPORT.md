# Module 4 · Improving evidence coverage in Willow Repair Café RAG

## Kick-off

Willow Repair Café helps visitors check fictional handbook policies before a visit or tool loan. A single message can combine two independent decisions, such as asking about appointment length and the late-arrival rule. If the retriever supplies only one policy, the local model has no evidence for the other. The Module 3 Hit@3 metric counts any relevant hit and cannot detect that failure.

The primary metric is **complete evidence coverage at K**. A compound question passes only when every annotated handbook section reaches the generator's similarity-gated context under a budget of K distinct sources. The model should have all the evidence needed to address every part. The acceptance target is a 30% relative gain at the existing budget of three sources. A second operational condition uses a tighter budget of two sources.

**End-to-end abstention** is the guardrail. An unsupported prompt passes only when the local model returns the existing handbook refusal and no citations. Single-policy evidence coverage is a regression check. For mixed questions, the live run records whether the supported part has the expected evidence and the unsupported part is explicitly unanswered.

The baseline is the submitted Module 3 tag `v1.1.0` (`f0eeb1c`). It embeds the complete question once, retrieves the K closest handbook sections, and gates them at cosine similarity 0.58. For the comparison, the corpus, encoder, similarity gate, generator, and source budget are held fixed. The labeled English set is independently readable against the 12-section fictional handbook. Six development prompts were allocated for implementation checks. The 41 held-out prompts include two- and three-part questions, single policies, wholly unsupported questions, and partial questions. The benchmark is authored for this handbook and is small enough to audit by hand.

## Iteration 1 · Split independent questions

Some composite inputs had no qualifying source because neither half dominated the combined embedding. The CLI now recognizes up to three independently phrased questions separated by a question mark, semicolon, or conjunction before an interrogative. It keeps a single query when a later clause contains an obvious unresolved reference. Each clause is embedded separately and uses the original 0.58 cutoff. Candidate allocation takes the first eligible source of each clause before considering the second, deduplicating by source ID and enforcing the original context cap.

On the original 26 compound questions at K=3, coverage rose from **18/26** to **23/26** (+27.8% relative). Several misses were due to a related policy ranking above the policy that answered the clause.

## Iteration 2 · Rerank with keyword evidence

Compound clauses now retrieve a wider semantic candidate pool of eight. The same cosine gate runs before reranking. Among eligible passages, a normalized keyword-overlap score adds up to 0.12 to cosine similarity, with title matches weighted above body-only matches. This lets lexical evidence help when closely related policies have similar cosine scores. Final context allocation still caps distinct sources at K. The single-question retrieval path uses the original rankings and budget.

| Complete evidence coverage | Budget | Baseline | Split | Hybrid | Hybrid gain |
|---|---:|---:|---:|---:|---:|
| Original compound benchmark | 3 | 18/26 | 23/26 | 24/26 | **+33.3% relative** |
| Original compound benchmark | 2 | 12/26 | 20/26 | 22/26 | +83.3% relative |
| Follow-up compound benchmark | 3 | 8/18 | 13/18 | 15/18 | **+87.5% relative** |
| Follow-up compound benchmark | 2 | 6/18 | 11/18 | 12/18 | +100.0% relative |

At K=3 the original benchmark gained 6 questions net, or 23.1 percentage points. After inspecting the first iteration's misses, I set aside 18 new compound prompts before testing the hybrid. That follow-up gained 7 net, or 38.9 points. Its paired exact test gave p = 0.0391 and a seeded question-bootstrap 95% interval of +11.1 to +66.7 points. The original set gave p = 0.0703 and a bootstrap interval of +3.8 to +42.3 points. The point estimates clear the 30% relative target on both sets. The samples are too small to conclude that the population's improvement is at least 30%.

In case `c04`, the baseline supplied an empty context for a question about both e-bike battery packs and clothing seams. The hybrid found `bike-intake` and `textile-intake`, and the local CLI cited both. An original-benchmark loss, `c25`, occupied one of three slots with late-arrival guidance for a question about appointment duration. Across all four three-policy questions, K=2 cannot recover every annotated section. At K=3, the hybrid recovered all three sources in only two of those four cases.

## Iteration 3 · Verify compound answers before displaying them

The live run exposed a failure that evidence coverage misses. After decomposition, an adjacent policy could pass the retrieval gate and the generator could still invent an answer about coffee, yoga, or dog access. I added a separate, schema-constrained verification call for each proposed compound answer. It receives the specific clause, proposed answer, and only the cited passages. Rejected clauses are marked unanswered when at least one other clause has a verified answer. If none do, the CLI gives the existing refusal. The check runs after retrieval, so the evidence coverage scores stay the same. It adds a model request for each compound clause that produces a candidate answer.

On the fixed live sample, the verified hybrid restored unsupported abstention to **4/6** (baseline 4/6, unverified hybrid 2/6). It found the exact citation set for **6/6** fully supported compound prompts (baseline 3/6), and explicitly answered the supported part and marked the other unanswered in **3/3** mixed prompts (baseline 0/3, unverified hybrid 2/3). These are small, manually auditable samples. The verifier still accepted an unsupported yoga answer in the completed run. The whole-question fallback also produced a non-answer with a citation for a missing replacement price. Exact-match evidence tests and the verification call help characterize remaining failures.

## Reproduction and audit

Run from the repository root with the existing Python environment. Start the local Qwen server using the [README](README.md) before running the final command.

```text
python rag.py index
python rag.py evaluate
python advanced_eval.py
python advanced_eval.py --generation --output ADVANCED_RAG_RESULTS.md --json data/advanced_eval_results.json
```

The [labeled cases](data/advanced_eval.jsonl) have stable IDs, splits, groups, and expected source IDs. The [generated results](ADVANCED_RAG_RESULTS.md) show both budgets and the live checks. The [per-question record](data/advanced_eval_results.json) preserves admitted source IDs and live responses. The replay uses the same index and paired questions for each strategy. The original-split baseline rankings were also captured against the unmodified Module 3 checkout before implementation.

Runs used Windows, Python 3.12, the repository's pinned FastEmbed and sqlite-vec versions, BAAI/bge-small-en-v1.5, and local Qwen2.5-1.5B-Instruct Q4_K_M. Retrieval scores use a fixed corpus and deterministic replay. Live generation can vary even at temperature zero. Citation checks compare expected source IDs and are a limited proxy for wording and factual completeness.
