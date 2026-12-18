# The request that waited for everyone else

*Building a single-device inference engine, from the first prediction to CUDA Graph replay*

Think about the last time a chat window began answering a question. There was a pause, then a burst of text. Perhaps it stopped halfway through a sentence and continued just when you were about to retry. The most interesting part of that experience may have been something you could not see. Someone else had just submitted a long document.

On one GPU these two people can make conflicting demands. The newcomer would like the document read immediately. The person already reading an answer would like the machine to do a tiny amount of work now, then do it again in a few milliseconds. Their requests might use exactly the same model.

To understand how those demands meet, we will build up the decisions made by mini-infer. You can follow the whole experiment in a Python process. The engine implements a dense Qwen3 model, a scheduler, attention backends and a memory manager. The HTTP server, network and fleet of replicas are outside the experiment.

One measurement will give us a puzzle to keep in mind. On a fixed batch of sixteen requests, storing history contiguously delivered **1,557 output tokens per second**. A more elaborate paged cache with specialized GPU attention delivered **887**. By the end we will know which change recovered much of that loss, what a CUDA Graph added, and why the fastest result still deserves a qualification.

## Give the model one job

Imagine the prompt has three pieces of text. A tokenizer, which maps pieces to entries in a vocabulary, turns them into [5,8,3]. Give the model those three integers. What comes back?

For every possible next token, the model can give us a score called a logit. There might be several plausible continuations. The engine can choose the highest score, a policy called greedy decoding, or use the scores to draw a random choice. Suppose it chooses 17. To continue it needs to ask a slightly different question. What comes after [5,8,3,17]?

Call the first pass over the prompt **prefill**. A subsequent pass consuming a prediction to get another one is a **decode** step. If the next two outputs are 21 and 42, stop and count the decode steps.

![Prefill and two later predictions](diagrams/04-generation.svg)

*The first output already exists when prefill ends. The model never reads the last prediction unless we ask it to continue.*

This explains a small discrepancy that will matter in every experiment. Three outputs required only two decode steps. A program that times three decode calls has given the model a different amount of work. A program that reserves room for every possible output may reserve a position the model will never use.

Inside the model the first operation looks ordinary. Look up the three IDs in a table of learned vectors. Now take those vectors through a sequence of layers. Each layer lets a position retrieve information from earlier positions in an operation called attention. It also transforms each row independently. After 28 layers in our Qwen3-0.6B checkpoint, another matrix multiply gives the vocabulary scores.

The weights governing those calculations are read from a model checkpoint and remain resident. Answering a second question does not require reloading all the weights. It does require *reading* them during computation. That difference between loading a model and moving its numerical data through the machine will matter later.

A valuable first implementation is almost wasteful. Send the complete history through the model every time. Compare every score, on the same fixed inputs, against the [Transformers reference](../tests/test_qwen3_reference.py). If a later change gives the wrong answer we will want this simple version around. The original [model and generation milestones](milestones.md) provide a point of comparison before the memory manager exists.

## Can we avoid reading the same question again?

Write out the lengths sent to the model for those three outputs. Three, four, five. Across the calls we process twelve positions through each layer. Yet the model has encountered only five input positions. Seven look redundant.

There is a trap. To predict the next word of “The capital of France is”, giving a model only “is” loses crucial information. We want to process just the new position while retaining enough of the past to answer new questions about it.

At one attention head, a position produces a **query**, a **key** and a **value**. Picture a query as a vector specifying a comparison. Its dot product with each key gives a score. After scaling and normalizing the scores, the model uses them as weights in an average of the values. If the query changes, the weights can change. Saving yesterday’s weighted average is insufficient. Keeping the keys and values lets us compute a different average tomorrow.

Why can we trust the saved rows? When input 17 arrives, the old query at token 8 still has exactly the same choices it had before. The causal mask forbids it from attending to anything to its right. All the operations outside attention in this decoder transform each position separately. The old rows therefore leave the first layer unchanged in exact arithmetic. Now repeat that argument at the second layer. It carries all the way up the network.

![Recomputation and incremental execution on the same history](diagrams/samples/f07.1.svg)

*In the final column the new query reads all five positions. The four old keys and values require no new projections.*

The **KV cache** saves those rows separately at each layer. An old query has already done its job. A new query can use the old keys and values directly. The number of input positions projected falls from twelve to five. The cost of a new query still grows with the number of keys it reads.

There is a simple way to break this argument. Edit the second input from 8 to 13. The third token still has ID 3. In our [CPU experiment](../examples/kv_reuse.py), its key at layer zero is unchanged. At layer one it changes. The token has already absorbed information from the edited position. A cache that identifies work by the latest token alone would make an error that a shape check cannot reveal.

Does that saved work show up in the clock? The [M2 observations](rewrite/evidence.md) use one 2,048-token prompt and 128 outputs in FP32 on an RTX 4070 Ti SUPER. The first output took about 231 ms without reuse and 229 ms with a contiguous cache. Both still had to read the prompt. The typical time per later output fell from about 251 ms to 10 ms. These old summary files lack token arrays for an exact comparison. Keep the fixed-input correctness experiment separate from that timing observation.

## Put a price on memory

For each computed position the checkpoint needs 28 layers of keys and values. There are eight KV heads, each with 128 coordinates. At two bytes per BF16 coordinate the cost is

```text
2 × 28 × 8 × 128 × 2 = 114,688 bytes = 112 KiB
```

There are sixteen query heads. Using sixteen in that formula would mistakenly charge for two independent copies of each shared key and value. This model uses grouped-query attention. Two query heads share one KV head.

Suppose sixteen requests each have 640 computed positions. Their combined history needs 1,120 MiB, without counting weights, workspaces or temporary arrays. The simplest growing cache uses concatenation. To add one position it builds a replacement holding the entire old history and the new row. During replacement the old allocation may still be live.

One natural fix is to reserve the maximum size up front. The next update goes straight into a slice. A write becomes cheap, but the capacity is occupied even if the request ends early. The [same-device sweep](tutorial/part-02-basic-engine/chapter-08-kv-budgets.md) makes this trade concrete. At sixteen requests preallocation raised throughput from roughly 777 to 902 tokens/s. At one it slipped from 99.39 to 97.64. Both measurements used 512 inputs and 128 outputs per request. “Avoid a copy” is a sound explanation of one operation. It is only a hypothesis about the whole system.

## The empty seat in the batch

For a moment forget memory and let every model call take one tick. There are two places. A needs four outputs, B one and C two. All are waiting. A and B start. The first tick gives them each a token. B is finished.

A fixed batch stays together until A ends. The worker starts C on tick five and finishes on six. What if the engine reconsidered membership after tick one?

![Two lanes showing a fixed wave and a refill](diagrams/09-wave.svg)

*The same seven useful predictions occupy a different amount of wall time when the worker can refill a place.*

Now C starts on tick two and finishes on three. A still finishes on four. Nothing about the neural network changed. The loop now asks who is ready to run after every iteration. This is **continuous batching**.

A new abstraction has appeared. Each request carries a prompt, generated IDs, a stopping policy and a reference to its history. These objects live longer than any particular group sent to the model. The scheduler can choose A and C together, but A may need one new input while C needs an entire prompt. A model runner turns that decision into one or more numerical calls.

This is why the [refill experiment](benchmarks/results.md#fifo-refill-and-padding) has two interesting answers. Eight requests compete for four places. When the runner grouped equal lengths together, switching from wave admission to continuous admission left the number of decode calls at 216. Mean time to first token fell from 731 to 499 ms. Output throughput barely changed at all, about 89 tokens/s either way. There was a real improvement for people waiting to see the first word, even though a chart of aggregate throughput would hide it.

Why so many tiny calls? A single new input per request gives us a tidy rectangle for the new queries. It gives us no such assurance for the histories.

## Give a request an address book

Consider a worker that reserves a large rectangular chunk of memory per request. If several conversations end, the holes they leave might be ample in total and awkward to combine. Supporting evolving membership is easier if consecutive positions can live in scattered physical rows.

Allocate a pool. Give each request an ordered list of physical slot numbers. The logical positions of A might occupy [3,7,2]. B occupies [5,8]. Slot 7 refers to A’s second position in every layer. The key at that address in layer zero differs from the key at the corresponding address in layer one. Only the numbering scheme is shared.

![Nine pool slots and two ordered request maps](diagrams/course/f11.1.svg)

*The host owns the maps. On a CUDA worker the large tensors live on the device. Freeing an index leaves the bytes behind.*

When B ends, its two slots are easy to reuse. The allocator knows which rows are available. The pool knows where the numbers live. Removing a request mapping and freeing the corresponding slots are separate operations. We will soon have a reason to do the first without doing the second.

This educational implementation makes a page exactly one token wide. It exposes the essential indirection without requiring a second coordinate inside each page. It also means a long history needs a long list of indices.

How would you use an ordinary dense attention implementation with this pool? Gather each request’s rows in sequence order. Add temporary columns to bring shorter rows up to the longest length. Mask the extra columns before normalizing the attention scores. Filling the padded values with zeros would be insufficient. An unmasked zero score contributes one to the softmax denominator.

The earlier eight-request experiment now looks different. With padding, continuous admission needed 79 decode calls instead of the wave version’s 110. Output throughput rose from about 134 to 164 tokens/s. This time the worker could use the available concurrency. The memory used for those temporary rectangles is the next target.

## Send the directions to the kernel

Concatenate our two address lists to get [3,7,2,5,8]. Mark the boundaries with [0,3,5]. To read B, take indices three up to five, giving physical slots 5 and 8. The GPU can perform that lookup itself. The CPU has no reason to read each key and send it back.

A GPU thread group can use an index to locate a row, then have neighboring lanes read neighboring coordinates. Scattered rows do not prohibit parallel work. Locality still matters. Reading many addresses and visiting scattered memory has a cost. The key difference is whether we first build and write a second dense copy of that history.

mini-infer uses a readable PyTorch reference and an optional CUDA backend built around FlashInfer. The latter plans attention for the current metadata, then uses the same layout with different numerical tensors at each layer. In one [longer BF16 workload](benchmarks/results.md), the naive version produced about 205 tokens/s and FlashInfer about 444. Each repeated its own outputs. Their generated IDs differed across modes. That creates a numerical investigation alongside the performance result.

Unequal prompts introduce another set of boundaries. A has already computed two of three positions. B has two new ones. Pack the three outstanding query rows together. A owns one and B two, so their boundaries are [0,1,3]. A can still read all three keys and B both of its own, so the **key** boundaries remain [0,3,5]. Reusing one list for both jobs would silently throw away part of the past.

This is the heart of packed prefill. We concatenate work while keeping the conversations separate. The [small M6 comparison](tutorial/part-04-memory-and-attention/chapter-14-packed-prefill.md) removed only two calls from a run of 87. The throughput gain was small. With many unequal prompts asking for only one output, prompt processing matters a great deal more. In that setting packing reduced 32 prefill calls to four at a running limit of eight.

## The second request for the same document

Suppose many people ask questions about a common document. We already proved that appending a question leaves earlier keys and values valid. Can we keep those vectors after the first person leaves?

A radix tree indexes token prefixes. A shared path stores an ordered series of slot IDs. When two prompts diverge, the path branches. Splitting a compressed edge changes the tree in CPU memory. All those expensive vectors can stay exactly where they were.

There are two catches. First, the cache contains keys and values, but the next user wants vocabulary scores. Even if the entire prompt matches, this engine leaves the final prompt token to be computed. That gives it a final hidden row to score. Second, the original writer can no longer free all the slots on completion. Some now belong to the tree.

![Two writers converge on an existing prefix and keep different suffixes](diagrams/course/f15.1.svg)

*The second writer may already have allocated private duplicates. Only the previously unmatched suffix needs to become a new branch.*

A later reader borrows the saved slots and pins the path. Eviction cannot reclaim those rows until the reader is finished. The manager can remove the reader’s mapping, release the pin and let the tree retain the rows for someone else. When the pool needs space it can evict unprotected leaves.

This makes one unsettling observation quite normal. In our [five-step CPU trace](tutorial/part-06-synthesis/chapter-22-request-lifecycle.md) the queue drains with 17 of 32 slots free. Five belong to one completed history and ten to another. Two of the ten were borrowed from an earlier prompt. They were counted once. Asking the manager to recover the whole pool returns all 32.

For 32 requests with 1,024-token prompts sharing 960 tokens, the [serial experiment](benchmarks/results.md) reused 31 × 960 positions. Only 3,008 prompt positions needed fresh computation. Throughput for one output per request rose from roughly 41 to 85 tokens/s. With eight requests arriving in the first group, none of those eight could see a completed sibling’s cache entry yet. Reuse fell to 24 × 960. The text was equally repetitive. The schedule changed the opportunity to share it.

## Back to the person waiting mid-sentence

We can now return to the long document. Let the worker process at most four new positions in a scheduling step. A is already decoding, so it needs one. B has a prompt of seven tokens, two of which the tree supplied. How should the worker spend the remaining three places?

Run B’s positions two through four. Its cursor reaches five. The model can compute scores at that point, but the question is unfinished. Suppress that prediction. On the next step process the remaining two positions and sample B’s first answer.

This is **chunked prefill**. Each chunk passes through every layer. The next chunk continues from the saved state. A gets more opportunities to run. B can wait longer for its first output. The token budget gives a bound on new queries, not on elapsed microseconds. A long history still takes time to read.

![Measured output rates across prompt budgets](diagrams/m8-budget.svg)

*The [M8 records](benchmarks/results.md) include the gaps between short-request outputs and the first-token delay for the long prompts. The 256-token run also has an output mismatch against unlimited.*

In the recorded twelve-request workload the median worst short-request gap fell from 106.74 ms with no limit to 26.51 ms at 256. But the 95th percentile gap rose from 11.50 to 24.41 ms. One rare long pause became a series of smaller interruptions. Mean first-token time for long prompts went from about 117 to 671 ms. Which users were we trying to help?

There is another opportunity here. Instead of sending A and B through separate model calls we can pack their new queries together. The engine still needs to remember each task’s role. One task can be a decode, another an unfinished piece of prompt and a third the final piece of a different prompt. Three selected hidden rows may yield only two new IDs. Recording which requests actually sampled prevents the second ID from going to the unfinished prompt.

In the [M9 experiment](tutorial/part-05-scheduling-and-gpu/chapter-18-mixed-batching.md) at budget 256, mixed execution reduced 193 forwards to 130. Throughput rose from 237.98 to 311.07 tokens/s. The BF16 answers differed. For another comparison at budget 512, the first difference for request zero came after 28 agreed predictions. Replaying their shared input with an uncached FP32 model favored the mixed result. The original batched scores are unavailable. It would be premature to blame either implementation, or to dismiss the difference as rounding.

## The cost hiding inside a single forward

We have reduced work, admitted new requests, changed how history is stored and combined unequal tasks. Why would that optimized design still lose to the plain contiguous cache in the opening puzzle?

Return to the particular workload. All sixteen prompts arrive together. Each has 128 input tokens and generates 128 outputs. Nobody leaves early. There is no vacancy to refill. The histories are always the same length. This is a friendly workload for a static rectangle.

A subtle cost appears if you watch how the new rows reach memory. In the ordinary paged path, the model computes the entire batch but the attention context loops over the sixteen requests separately for every layer. Each visit writes one key and one value. At 28 layers that is 896 indexed write calls per decode forward.

![Same destination slots with four request-level writes or one batch-level operation per layer](diagrams/course/f21.1.svg)

*Count operations at the cache interface. These numbers are derived from the code. A profiler would be needed to count GPU kernel launches.*

Gather the sixteen **new destinations** into one index vector. Every layer can now write all sixteen keys at once and all sixteen values at once. The count drops to 56 indexed calls. The same physical rows receive the same amount of new data.

With the same paged storage and attention backend, eager batched writes delivered 1,711 tokens/s. That change alone took us past the 1,557 contiguous result. A [separate paired timing experiment](benchmarks/results.md#decode-write-costs) places the saving largely after the first output. There is evidence of a substantial cost in how we updated the cache. The experiment does not decompose every millisecond into Python overhead, index construction and device execution.

## Record the work that repeats

A GPU can finish a small operation faster than the CPU can prepare the next launch. Across many layers those gaps can add up. CUDA Graph capture records operations and their dependencies. A replay submits that recorded work again. The kernels still execute. New answers still depend on new inputs.

One puzzle remains. If recorded operations refer to the same addresses, how can the very next batch consist of different requests?

![Fixed buffers contain different values on two replays](diagrams/samples/f20.3+4.svg)

*Read down from the slot vector. The address of the vector is stable. The number inside it tells the GPU which row to update.*

Reserve permanent input buffers. Before each replay write the new IDs, positions and slot numbers into them. On the first call, row zero might contain slot 4. On the next it contains 24. The device reads that changing integer from the same place and uses it to reach a different destination in the shared pool. The attention plan and the read indices must be refreshed too.

The host still chooses the requests, reserves slots and prepares metadata. One replay performs one eligible pure decode forward. Then the host records logical progress and samples. A mixed call takes another path. A new exact batch size may require a separate capture and workspace. Our [small experiment](../examples/replay_slots.py) deliberately omits the slot update. Both output numbers are correct while the wrong memory gets overwritten. This is why a serious replay test compares state as well as answers.

## Read the five bars one last time

![Five paths for the same sixteen requests](diagrams/29-generation.svg)

*Qwen3-0.6B, RTX 4070 Ti SUPER, BF16, sixteen identical 128-token prompts and 128 outputs each. Two warmups and five timed runs per mode. [Raw IDs and timings](../benchmarks/results/validation/end-to-end.json) include tokenization and conversion back to text.*

The endpoints are 222.45 and 2,815.03 output tokens/s, a factor of **12.65**. The first difference from the uncached answer occurs at zero-based output 50 of request zero. The three paged paths agree on all recorded IDs. Within that group changing the writes and enabling replay together yield **3.17×**. Replay over batched eager alone contributes about **1.65×**.

A person submitting a long prompt to a busy worker need not see either factor. The fixed batch never exercises staggered arrivals or the worst pause in a stream. To answer the question we started with, observe when each person arrived and when each token became visible. Then follow the particular iteration that made them wait. Did the scheduler give the time to a long prompt? Did the worker read a long history? Did the GPU wait for another submission?

You can start with [one request and a tiny CPU model](tutorial/part-06-synthesis/chapter-22-request-lifecycle.md), then [design a controlled measurement](tutorial/part-06-synthesis/chapter-23-measurement.md). The [course](tutorial/README.md) builds the machinery in between. The [historical tags](milestones.md) preserve the steps that led there.

The experimental progression draws inspiration from Eason Huang’s [engine walkthrough](https://easonhuang.dev/blog/llm_inference_engine) and [vllm-ladder](https://github.com/GuyOnWifi/vllm-ladder). Aleksa Gordić’s [Inside vLLM](https://www.aleksagordic.com/blog/vllm) inspired the focus on one worker’s decisions. The diagrams and measurements here come from mini-infer.
