# Willow Repair Café RAG

Willow Repair Café RAG is a handbook assistant for a fictional community repair café. Visitors can ask in everyday English about appointments, accepted items, lending, accessibility, or volunteering. Answers cite the handbook sections they use and display those excerpts so visitors can check the details. The CLI runs locally and the standard configuration uses no API key.

**Demonstration** · [Watch or download the presenter-narrated demo](https://github.com/ainelk/willow-repair-cafe-rag/releases/download/v1.1.0/repair-cafe-rag-demo.mp4) · [Narration script](DEMO.md)

**Module 4** · [Advanced RAG report](ADVANCED_RAG_REPORT.md) · [Generated benchmark results](ADVANCED_RAG_RESULTS.md)

## Run it

Requirements are Python 3.12, a platform with SQLite extension loading enabled, a recent llama.cpp release, and enough disk space for about 1.3 GB of model weights and caches. The initial setup requires network access. Tested platform details appear below.

1. Create a virtual environment and install the dependencies.

   **Windows PowerShell**

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe rag.py index
   .\.venv\Scripts\python.exe rag.py inspect
   ```

   **macOS or Linux**

   ```sh
   python3.12 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   .venv/bin/python rag.py index
   .venv/bin/python rag.py inspect
   ```

2. Download the CPU build of [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) for your platform and the Q4_K_M GGUF from the [official Qwen model repository](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF). Keep the server running in another terminal. Add the executable's directory to your PATH or invoke it using its full path.

   ```text
   llama-server -m "<path-to>/qwen2.5-1.5b-instruct-q4_k_m.gguf" --alias repair-cafe-local --host 127.0.0.1 --port 8081 -c 2048 -np 1
   ```

3. Ask a question. The examples below use the virtual environment's Python. Substitute the path used in step 1 if the environment is inactive.

   ```text
   python rag.py ask "What are the conditions for renewing a tool loan?" --trace
   python rag.py ask "Do you offer weekend sourdough baking classes?" --trace
   python rag.py chat --trace
   python rag.py evaluate
   python rag.py evaluate --generation
   python advanced_eval.py
   ```

   `chat` accepts independent questions. Type `/quit` to exit. `--trace` shows the query vector dimensions, similarity scores, and passages eligible for the model. The basic evaluation requires only the index and embedding model. Add `--generation` with llama.cpp running to check the full question-to-answer path.

The index is stored in `.cache/handbook.sqlite3`. Re-run `index` after editing the corpus. The connection defaults to the local llama.cpp server. An OpenAI-compatible endpoint that supports JSON Schema responses can be configured with `RAG_BASE_URL` (including `/v1`), `RAG_CHAT_MODEL`, and `RAG_API_KEY` if needed. An external endpoint receives the question and selected handbook passages.

## Data and design

[The source dataset](data/handbook.jsonl) contains 12 original, synthetic English entries covering visits, repair categories, tool lending, accessibility, privacy and volunteering. Each entry is a standalone chunk with a stable source ID, title, topic, audience, edition, and policy text. The fictional rules make expected answers independently checkable and carry no real member data. [The labeled retrieval cases](data/eval.jsonl) contain paraphrased questions and four unsupported subjects.

```mermaid
flowchart LR
    A[Handbook JSONL] --> B[FastEmbed document encoder]
    B --> C[(SQLite and sqlite-vec)]
    D[Question in the CLI] --> E[FastEmbed query encoder]
    E --> C
    C --> F[Keep high-similarity candidates]
    D --> G[Qwen selects sources]
    F --> G
    G --> H[Qwen answers from selected passages]
    D --> H
    H --> I[CLI displays answer and excerpts]
```

1. The `index` command in [rag.py](rag.py) reads the handbook, embeds each title and passage using FastEmbed's BAAI/bge-small-en-v1.5 model, and writes 384-dimensional vectors to a cosine `vec0` table. A separate table stores the source text and annotations and joins to the vector table by row ID. A corpus hash and model metadata detect stale indexes.
2. SQLite performs nearest-neighbor search in the same embedding space with a cosine cutoff of 0.58. A single question uses the three closest passages. Clearly marked compound questions are split into independent clauses. Their candidates are reranked with keyword overlap and allocated across clauses within the same three-source budget. If no passage clears the cutoff, the CLI abstains without calling the LLM.
3. `ChatClient` sends each question or clause and its surviving passages to Qwen2.5-1.5B-Instruct through llama.cpp. The first request uses a JSON Schema to restrict source IDs to retrieved passages. The second request receives only the selected passages. For compound questions, a final model call checks each proposed answer against its cited passages. The CLI displays answers with citations and labels unsupported clauses when another part can be answered.

## Evaluation and limitations

Run `python rag.py evaluate` for Hit@3, mean reciprocal rank, the retrieval gate result for unsupported questions, and per-question results. With Python 3.12.10 on Windows x64, the expected section was among the top three qualifying passages for all 11 in-scope questions (MRR@3 0.939), and the retrieval gate rejected all four unsupported questions. The demo uses the local Q4_K_M model on llama.cpp build 12844.

Run `python advanced_eval.py` to compare the Module 3 baseline and the Module 4 retrieval iterations on the labeled compound-question benchmark. Add `--generation` with the server running to include the compound-answer verifier, abstention, and citation checks. The Module 4 report gives the metric definitions and reproduction commands.

Run `python rag.py evaluate --generation` to check cited source IDs, selected policy facts, and abstention. The additional Saturday closing-time question tests whether the language model abstains when it receives passages about the lending desk that contain no hours. Fact checks look for labeled phrases and are useful for regression detection. The command prints every answer for manual checking of completeness and meaning.

The live model passed 15 of 16 answer-and-citation checks, including all five abstentions. A loosely phrased renewal question received the right source, duration, and deadline, but the generated summary omitted the one-renewal limit. The cited policy excerpt displayed the limit. The more direct renewal question in the demo returned the full rule.

The small corpus covers the fictional handbook's scope. Hours, live availability, prices beyond the stated policy, and on-the-spot repair advice are outside that scope. The similarity cutoff was calibrated against a small set. The answer is rejected if it introduces a numeric value written as digits that appears in neither the question nor the selected passages. Citation and numeric checks reduce some errors. Read the cited excerpts to verify qualitative claims and policy completeness.

Libraries and model documentation: [FastEmbed](https://github.com/qdrant/fastembed), [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), [sqlite-vec](https://github.com/asg017/sqlite-vec), [llama.cpp server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), and [Qwen2.5-1.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF).
