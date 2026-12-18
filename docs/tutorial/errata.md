# Reading limits and corrections

The [course](README.md) follows the code at d0f6e7e. Its 25 chapter numbers are independent of milestone tags and the [twelve original lab IDs](exercises.md). Older bookmarks open short guides to the current chapters. The numbered labs now run directly from this edition.

- The historical M10 eager write flag was not forwarded to the runner. [Chapter 21](part-05-scheduling-and-gpu/chapter-21-batched-writes.md) uses later validation files with counters.
- The historical pure-decode timer stopped before explicit step synchronization. Compare [timing boundaries](../rewrite/evidence.md) before comparing old and new runs.
- Exact output disagreements remain in M5, M8, M9 and some M10 workloads. A repeated output within a path does not resolve them. [Chapter 23](part-06-synthesis/chapter-23-measurement.md) describes the common-history diagnostic.
- Paged storage currently uses one token per physical slot. Changing the legacy page size field alone does not change the kernel layout.
- The five-step trace runs on CPU. CUDA Graph eligibility in the discussion is hypothetical. [Hardware checks](../rewrite/review.md) were performed separately.

When reporting a problem include the chapter, heading, checkout, device, command and first unequal value. See [contributing](../contributing.md).
