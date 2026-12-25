### ColdCpuView: under the direct landing, a prefetched row is no longer read from disk a second time

With the direct (preadv-scatter) landing, every fill writes straight into the view's stacks, but only a demand
`ColdCpuView.ensure` stamped a slot as current. A row the tier filled on its own, in practice a speculative prefetch,
therefore looked like one filled before the landing existed: the next demand dropped it and read it again. Every
correctly predicted row cost two disk reads, so a prefetch under the direct landing saved none. Measured on CPU, two
rows prefetched and then demanded: 4 reads under the direct landing, 2 under the copy landing.

The view now records, per slot, the (key, generation) its own landing was last asked to fill. A demand that finds a
row published at that slot and generation adopts it and stamps it, with no read. The record is written when a fill is
submitted and is consulted only for a row the tier has published, which the tier does only after the whole read has
landed, so a fill that failed part-way is never adopted. A row resident before the landing existed has no record and
is still dropped and re-landed, as before.

`ColdCpuView.stats()` gains `adopted_fills`. Served bytes are unchanged; the copy landing is unchanged.
