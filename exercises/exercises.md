# Exercises

Work through these after `python src/build_index.py` and
`python src/query_index.py` both succeed once.

## 1. Read the default query result (warm-up)
Run `python src/query_index.py` with no arguments. All three namespaces
should surface something from the "Product Quality & Freshness Guarantee"
section for the swollen-milk-bottle query. Do the three strategies return
the *same* chunk, or different ones? Which one gives you the cleanest,
most self-contained passage to hand to an LLM as context?

## 2. Try a query that spans two facts in the same paragraph
```bash
python src/query_index.py "What happens to my AtlasMart Rewards points if I don't use them?"
```
The full answer needs two adjacent sentences: the redemption rate ("100
points = 10 MAD off") and the expiry rule ("points expire after 18
months"). Check the returned chunks for each strategy -- did any of them
split these two sentences apart? If not here, go find a spot in the
document where two related facts sit in *different* paragraphs (a bigger
gap than this one) and test with a query that needs both.

## 3. Shrink the chunk size and watch it break
In `chunking.py`, temporarily change `DEFAULT_CHUNK_SIZE` to `150`. Rebuild
the index (you'll need a new index name, or delete and recreate -- see
Exercise 5) and re-run a query. What happens to fixed-size chunking at
this size? Why does recursive chunking handle it more gracefully?

## 4. Add a fourth strategy: semantic chunking
Research **semantic chunking**: instead of a size or structure rule, you
embed each sentence, then group consecutive sentences into a chunk only
while their embeddings stay similar to each other -- a topic shift starts
a new chunk. Sketch (in comments, or in real code if you want the
challenge) what `semantic_chunks(text)` would need: sentence splitting
(you already have this from `sentence_chunks`), an embedding call per
sentence, and a similarity threshold. Why is this strategy more expensive
than the other three, and when would that cost be worth it?

## 5. Clean up between experiments
Pinecone's free tier has a limit on total indexes. Add a small script,
`src/delete_index.py`, that deletes the `atlasmart-retail-kb` index
(`pc.delete_index(INDEX_NAME)`) so you can rebuild from scratch after
changing a chunking parameter.

## 6. Metadata filtering
Every record upserted in `build_index.py` carries `chunking_strategy` and
`chunk_index` as metadata fields. Modify `query_index.py` to also record
the source *section* (parse the `##` heading each chunk falls under) as
metadata, then add a filtered query that only searches within, say, the
"Returns & Refunds Policy" section. When would a RAG system want metadata
filtering instead of relying on embedding similarity alone?

## 7. Bonus: hybrid search
Pinecone also hosts a sparse embedding model, `pinecone-sparse-english-v0`
(lexical/keyword-based, not semantic). Research how to create a second
index with that model and combine its results with `multilingual-e5-large`'s
dense results (hybrid search). What kind of query does dense search
struggle with that sparse search handles well? (Hint: think about queries
containing an exact product code, a store name, or a specific number.)
