# Demonstration transcript

The video shows output recorded from the local CLI. The script follows the same sequence as the demonstration.

## 1. The idea

This is Willow Repair Café, a handbook assistant for a fictional community workshop. Visitors can ask about appointments, the tool library, and what they can bring. The assistant shows which handbook passages support its answers, so visitors can check the details for themselves.

## 2. The source data

The project README explains how to run the system and what it can answer. The dataset contains twelve original handbook sections. Each section has a title, a stable source ID, a topic, an audience, and an edition. One section, for example, explains when a visitor can renew a tool loan.

## 3. Indexing and vector search

The index command converts each handbook section into a three hundred and eighty-four dimensional embedding. SQLite stores the text and the vectors. The inspect command confirms that the database contains twelve vectors and that search uses cosine similarity to find the closest passages.

## 4. Passing context to the language model

When a visitor asks a question, the application embeds it with the same model and retrieves the closest passages. The original question and relevant excerpts are sent to a local Qwen language model. The model uses that context to choose the evidence for the answer.

## 5. Asking the assistant

Here I ask whether I can renew a tool loan for another week and when I need to ask. The renewal policy ranks first. It gives the allowed extension and says to request it before the due date. The assistant displays the source so I can check the exact wording.

## 6. Unsupported questions and evaluation

Next I ask about sourdough classes. The handbook has no relevant passage, so the assistant explains that it cannot find an answer. In my retrieval evaluation, all eleven in-scope questions found the expected section in the top three, and all four unsupported questions were rejected by the similarity filter.
