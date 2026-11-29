# Demonstration transcript

The video uses synthesized narration and shows output from the local CLI. The text below can also serve as a script for a presenter.

## 1. The idea

Willow Repair Café is a fictional community workshop. Its visitors need quick answers about appointments, the tool library, and what they can bring. This assistant uses the café's handbook to answer questions and shows the passages behind each answer. The README documents the setup, design, and limits.

## 2. The source data

The handbook has twelve original source entries. Each entry is a standalone chunk, with a stable ID, title, topic, audience, and edition. Here is the rule for tool renewals. A member can ask for one more week if nobody is waiting and they request it before the due date.

## 3. Indexing and vector search

The index command embeds each handbook title and passage using the B G E small English model. Each embedding has three hundred and eighty-four dimensions. SQLite stores the original text and the vectors. The inspect command confirms twelve vectors and cosine search.

## 4. Passing context to the language model

The command line embeds the question using the same model. SQLite ranks the three closest passages. The application keeps passages above the similarity cutoff, then places them in the chat request alongside the original question. A local Qwen model served by llama dot C P P generates the answer.

## 5. Asking the assistant

Here is a visitor asking whether they can renew a tool loan for another week and when to request it. The trace shows that the tool renewal section ranks first. The answer cites that section, and the command line prints the original excerpt so the visitor can verify the renewal details.

## 6. Unsupported questions and evaluation

The next question asks about sourdough classes. None of the retrieved passages reaches the cutoff, so the application skips the chat request and says it couldn't find an answer in the handbook. The evaluation command checks labeled questions about the café and questions outside its scope. These checks measure retrieval on this small dataset.
