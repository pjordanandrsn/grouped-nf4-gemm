### ArenaExpertSource: a failed or interrupted fetch cannot spoil the next one

When one read of `ArenaExpertSource.fetch_raw` failed, or an interrupt ended the call, its other reads went on writing into buffers the next fetch reused. The retry could then return another expert's bytes under the requested expert's name, with the right shape and no error.
A fetch that did not finish now gives up its buffers, and the next one allocates its own. Fetches from several threads take turns; before, they wrote the same rows. A fetch that succeeds returns the same bytes from the same reused buffers.
