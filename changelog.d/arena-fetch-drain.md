### ArenaExpertSource: a failed fetch waits for every read it started before it raises

`ArenaExpertSource.fetch_raw` collected its reads with `f.result()` in a loop, so the first failed read raised out of
the fetch while the others were still running. Those reads write into the landing buffers and the staging, which the
object reuses for every fetch. A caller that caught the error and fetched again could have a late read from the failed
call land in the row the retry was filling: the retry then returned another expert's bytes under the requested
expert's name, with the right shape and dtype. Reproduced on CPU on both the scatter path and the copy path.

`fetch_raw` now waits for every read it submitted before it raises, as `ColdTier` drains a failed batch. The first
failure in submission order is the one raised. The wait is in a `finally`, so a read that cannot be submitted (an
expert the arena does not hold, an unaligned view) and a `KeyboardInterrupt` do not skip it. On the copy path a whole
chunk lands before any of it is copied out.

The class was single-caller by construction and now says so: a second `fetch_raw` on the same source while one is
running raises a `RuntimeError` that names the reason, where before the two would have written the same rows.

A successful fetch returns the same bytes on both paths. A fetch that fails now returns later, by however long its
slowest outstanding read takes.
