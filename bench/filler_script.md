# Filler recall clip: 60-second reading script

Read the script below aloud at a natural conversational pace, as if answering a system-design interview question. It should take about 60 seconds.

Say every `{braced}` word exactly as written, as a real filler, and keep going without stopping the take. Do not read the braces. Do not say any other fillers. Read the unbraced words as plain text.

The block marked `script` is also the reference transcript. `bench/filler_score.py` parses it: each braced span is one filler occurrence at that position, and `um` / `uh` are the filled pauses that the 80% recall gate counts. `you know`, `like` and `so` are reported but not gated.

```script
So, let me start with the requirements. {um} We are building a link shortener, and reads will outnumber writes by a huge margin. {so} the first thing I would do is separate the read path from the write path. For writes, {uh} I would generate a short unique key, {um} probably from an incrementing counter. For reads, {you know} a small set of links is extremely popular, {uh} so I would put a cache in front of the database, {like} Redis, with a least recently used eviction policy. {uh} The database itself can be a simple key value store, {um} partitioned by a hash of the key. {so} the main trade off is consistency versus latency. {um} I would accept slightly stale reads from replicas, {you know} because a short link almost never changes. {uh} Finally, I would add rate limiting and monitoring, {like} alerts on cache hit ratio, {um} so we notice problems before users do. {uh} That is the overall shape.
```
