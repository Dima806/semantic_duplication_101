# Semantic Duplication 101: The Clones Your Linter Misses

I planted 100 pairs of duplicate functions, then ran a classic token-based clone detector over them. It found 30 and missed the other 70.

You have run a check like this. A linter (an automated tool that flags problems in your code) scans your project and comes back almost empty. The short report makes the codebase feel clean, when it often is not. It only measured how the code is spelled (its exact text), and ignored code doing the same job a different way.

A code clone is a second piece of code similar enough to count as a copy, from identical text to identical behaviour written differently. There are four types. Type-1 is an exact copy, give or take whitespace and comments. Type-2 renames the identifiers. Type-3 restructures the code, say a loop rewritten as a comprehension, or statements reordered and a helper inlined. Type-4 re-implements the same behaviour from scratch in different code, sharing almost no text with the original. That last kind is what coding agents (AI assistants) produce when they rewrite instead of copy, and what a spelling-based tool cannot see.

**A clean report from these tools rules out only copied and renamed code, Type-1 and Type-2. The restructured and rewritten duplicates, Type-3 and Type-4, never show up in it.**

## An arena with known duplicates

To show that, I built a small arena where I set the truth myself. I wrote 10 base behaviours (sum a list, find a maximum, count vowels, and so on). For each one I planted an original plus one clone of every type, and I added 5 look-alikes: functions that share the shape of a real one but compute something else, like minimum instead of maximum. That is 55 functions in 5 folders, so the copies do not sit next to each other. The five variants of each behaviour are all duplicates of one another, ten pairs each, 100 in all, known because I planted them.

Three detectors score every pair from 0 (unrelated) to 1 (identical); above its threshold, a pair counts as a match. They are an exact hash, a token detector, and an embedding (explained below). The embedding is hand-built and reads code structure. The run is reproducible (fixed random seed) on two CPU cores, no GPU, no account.

![fig_03_arena.png](outputs/figures/fig_03_arena.png)

The chart plots recall, the share of planted clones each detector finds, by type. Token covers Type-1 and Type-2, exact only Type-1, and both fall to zero on Type-3 and Type-4. The embedding finds clones across all four types, 80 percent of the restructured and 60 percent of the rewrites. The shaded band is where the tools most teams rely on go blind.

## What the classic tools catch

The exact detector reformats each function to a standard layout (dropping comments and spacing), then turns it into a short signature (a hash). Two copies that differ only in layout get the same signature, so it catches Type-1 and nothing else.

Token matching is what most production clone tools use. A token is one piece of code, like a variable name or a bracket. It rewrites every name to one placeholder, so renamed copies collapse onto the original, then compares short runs of tokens. Renaming variables does not break the match, so it catches Type-2. Reorder or restructure it, though, and the token runs stop lining up, so nothing matches. Detectors built for near-miss clones, like NiCad, tolerate gaps and recover some Type-3; a plain one like this does not.

On restructured code and rewrites it scores a flat zero, finding 30 of the 100 pairs. The 70 it misses are exactly those.

## Why the token detector misses the rest

Plot every pair by its token score and the two groups separate.

![fig_01_token_scores.png](outputs/figures/fig_01_token_scores.png)

The real duplicates fall into two camps. A few sit far right near 1.0, the exact and renamed copies, whose token runs line up. The rest pile up on the left with the unrelated pairs, below the token cutoff of 0.60. A restructured clone shares some tokens, but not enough in a row; a rewrite shares almost none. That is expected, because it only compares surface form.

## How an embedding reads meaning

An embedding turns a function into a vector, a list of a few hundred numbers, placed so similar functions land near each other. Nearness is cosine similarity, a score from 0 to 1 for how closely two vectors point the same way, 1.0 when they line up exactly. It is the same idea as semantic search. An embedding is built from what the code does, so two functions that compute the same thing can land near each other even when their text differs.

The hand-built detector reads a few traits off the syntax tree (the code's structure as a tree): does it loop, add things up, return a collection, recurse. A trained model reaches further, placing even a from-scratch rewrite near its original, though it does not escape the catch below. Every arena number so far is the hand-built detector's. The grid below is a separate run of a real trained model (sentence-transformers), light enough for an ordinary laptop, no account or network.

![fig_02_real_model.png](outputs/figures/fig_02_real_model.png)

Brighter means more similar. The real versions of sum-a-list score 0.53 to 0.76 against the original, above the unrelated count_vowels at 0.31. The look-alike sum_absolute scores 0.78, above every real one, likely because this general-purpose model still reads the names, which a rename changes and the look-alike kept.

## The copies in other folders

Because I scattered the variants across folders, a neighbour-only tool never connects them. This detector does not care where a function sits.

![fig_02_embedding_space.png](outputs/figures/fig_02_embedding_space.png)

This is a 2D projection of those vectors, a line drawn between every planted pair. The clones cluster, and the lines cross the plot freely, joining copies in different folders. Eighty of the 100 true pairs sit in a different folder from their twin, and the detector links three in four of them. These are the copies nobody remembers writing, the same helper written twice in two different services. The plot shows only two dimensions; the scores I quote are computed across all of them.

## The precision cost

Reaching the meaning-level clones means the embedding also scores some non-duplicates high, so its precision (the share of hits that are real) drops.

![fig_03_precision_recall.png](outputs/figures/fig_03_precision_recall.png)

The exact detector never errs but finds only 10 percent of the duplicates. The token detector finds 30 percent of them at 59 percent precision. The embedding finds 77 percent at 39 percent precision, catching most real duplicates but leaving a far noisier report.

## A look-alike scores just as high

I planted the 5 look-alikes on purpose, each shaped like a real behaviour but changed in one place: maximum becomes minimum, count-positives becomes count-negatives, a test flips from "in" to "not in", a copy keeps the order instead of reversing it, and a sum becomes a sum of absolute values. The hand-built detector tracks none of these flips, so it reads every one as a copy, scoring them above its 0.80 match line, several at 1.0.

![fig_03_token_vs_embedding.png](outputs/figures/fig_03_token_vs_embedding.png)

Each pair sits at its token score (across) and its embedding score (up). The genuine duplicates ride high on the embedding axis whatever their token score, and so do the look-alikes (the x marks). Nothing in the score tells a true duplicate from one that only looks like it. **A high score just says the two functions look alike. Whether they behave alike is a separate question, and merging a pair that does not is how you ship a bug.**

## Running the code settles it

The detector only produces candidates. Deciding on each is manual work that needs evidence, and that evidence is behavioural. Run both functions on the same inputs and compare the output.

```python
def same_behaviour(f, g, inputs):
    if not inputs:
        return None               # nothing to run on: hold, do not merge
    for args in inputs:
        try:
            if f(*args) != g(*args):
                return False      # one difference: keep them separate
        except Exception:
            return None           # will not run: hold, do not merge
    return True                   # passed every input: a merge candidate
```

Run every flagged pair through it and the report sorts into three piles.

![fig_04_triage.png](outputs/figures/fig_04_triage.png)

Of the 196 pairs the embedding flagged, 78 give identical output on every input (candidates to consolidate), 65 differ on at least one (kept separate), and 53 will not run or have nothing to run on (held). The 78 need not match the 77 recovered earlier; one counts pairs that behaved identically when run, the other counts planted pairs found. All 5 look-alikes were flagged, and running them sent every one to keep-separate. **Passing on the inputs you tried does not prove the two will always agree, so a pair you cannot pin down stays separate.**

## Run it on every commit

A duplication check is only useful if it runs on every change, at commit and in CI (continuous integration). Tools like Slopo (an embedding-based duplication checker) run a model on your own machine with no API key, so no code leaves the box. Point it at your source, since it does not read your .gitignore, and keep the ignore list narrow: silence a pair you reviewed and can explain, rather than the whole report, which just hides duplication.

![fig_06_stack.png](outputs/figures/fig_06_stack.png)

Duplication detection is the top layer of a stack and does not replace the rest. Linters and the type checker cover syntax and types, a dead-code pass flags the unused, and the convention checks enforce house rules. The layers catch different failures, so you run all of them.

## What I would take away

- A short clone report means your tool reads spelling. Surface tools catch copies and renames but miss restructured or rewritten code, the kind agents churn out when they rewrite instead of copy.
- An embedding recovers the meaning-level clones and the cross-folder copies, 77 percent recall here against the token detector's 30 percent. That reach costs precision (39 percent), so expect false alarms.
- Look-alikes score as high as real duplicates, so a high score means the two resemble each other and nothing more. Every hit is a review decision you settle by running the code; if you cannot prove two are the same, hold.
- The goal is removing code you do not need; a shorter report for its own sake just hides duplication. These numbers come from a planted corpus, a set of functions with known duplicates, so run your own on your code.

Code, notebooks and a small app:

https://github.com/Dima806/semantic_duplication_101

The nearest-neighbour search this leans on:

https://github.com/Dima806/vector_search_101

What a code embedding is made of:

https://github.com/Dima806/embeddings_101

Reading a 2D embedding projection honestly:

https://github.com/Dima806/tsne_101

Where the near-duplicate slop comes from:

https://github.com/Dima806/harness_101

Tags: Software Engineering, Machine Learning, Data Science, Code Quality, Python

## References

1. Roy and Cordy, A Survey on Software Clone Detection Research (2007), Queen's University Technical Report
2. Schleimer, Wilkerson and Aiken, Winnowing: Local Algorithms for Document Fingerprinting (2003), ACM SIGMOD
3. Kamiya, Kusumoto and Inoue, CCFinder: A Multilinguistic Token-Based Code Clone Detection System (2002), IEEE Transactions on Software Engineering
4. Cordy and Roy, The NiCad Clone Detector (2011), IEEE ICPC
5. Reimers and Gurevych, Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks (2019), EMNLP
