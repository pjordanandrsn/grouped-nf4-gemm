### CPU kernels: a call's `threads` no longer changes the process's OpenMP thread count

`gemv_nf4_grouped_cpu(..., threads=n)` and the other four grouped CPU kernels called `omp_set_num_threads(n)` and never put it back. PyTorch's
Linux CPU wheel (read on 2.8.0) shares its OpenMP library with them. So one call with `threads=1` left PyTorch's own CPU work, and every later kernel call with `threads=0`, on one thread
until the process ended. To see whether a program was hit, compare `torch.get_num_threads()` before and after the call on the old version. A call
without `threads`, or under the worker pool, never did this.
The count is now a `num_threads` clause on the kernel's own parallel region, and `threads=0` still means the caller's count. No output byte changes.
Speed was not measured.
