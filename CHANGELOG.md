# Change Log

## [0.3.6] - 2026-12-07

### Changed

- Sequential runs print the same progress lines as parallel ones in every
  mode.

- The parallel birthday-spacings test with decimation reports the number of
  effective cells in the header, as the other tests do.

### Improved

- Without a tradeoff, the parallel birthday-spacings test computes spacings in
  place, as the sequential one does, and it uses half the memory; on machines
  with many cores the points are still sorted bucket by bucket.

- All public types implement `Debug`.

- The sequential birthday-spacings test with a tradeoff sorts intervals and
  classes with the multithreaded sort, as every other test does.

### Fixed

- The header of a sequential birthday-spacings test with a tradeoff now reports
  the memory of both its buffers, and not just that of the spacings of a class.

- The documentation states that `m` is the number of points kept in memory at
  a time, and that the birthday-spacings test with a tradeoff keeps also as
  many spacings; sizes are given in binary units.

- The header of a parallel collision test with checkpoints (`-c -P`) now
  reports also the memory of the thread regions of a stage, which follow the
  accumulated points: with few checkpoints it was underestimated by up to a
  factor of two.

- With checkpoints (`-c`), the number of samples of a stage overflowed when
  the samples to scan times the number of checkpoints reached 2⁶⁴ (e.g.,
  2¹⁶ points with *t* · *d* = 32), and the run scanned a wrong number of
  samples.

- A test that would draw 2⁶⁴ outputs or more is rejected with an error
  message instead of a panic.

- With `-b` equal to *t* · (*u* − *d*) each pass covers a single cell, and
  the progress lines printed `p=NaN`.

- `--reps 0` is rejected: it used to run no repetition and to print a
  *p*-value of 0.5.

- The help of `-b` stated the saving in space and the slowdown with respect to
  two different tests; an error message referred to a nonexistent `-m` option.

- `poisson_tails` returns `None`, as documented, for counts that do not fit a
  `u64`, instead of saturating.

## [0.3.5] - 2026-12-04

### New

- `xoroshiro128pp` feature.

## [0.3.4] - 2026-12-01

### New

- Features `lcg_64_64_0xd1342543de82ef95` and `lcg_64_64_0x5851f42d4c957f2d`
  for the 64-bit affine congruential generators with the multiplier of Table 6
  of Steele and Vigna and with the multiplier of Knuth's MMIX (in both cases,
  with increment one).

- Features `lcg_64_64_0x27bb2ee687b0b0fd`, `lcg_64_64_0x2c6fe96ee78b6955`, and
  `lcg_64_64_0x369dea0f31a53f85` for the 64-bit affine congruential generators
  with the three multipliers for modulus 2⁶⁴ of Table 4 of L'Ecuyer's “Tables
  of linear congruential generators of different sizes and good lattice
  structure” (with increment one).

## [0.3.3] - 2026-11-12

### New

- Features `ranlux_0`, …, `ranlux_4` for Lüscher's RANLUX at the five luxury
  levels, with jump-ahead through the underlying 576-bit LCG.

- The `LACUNARY` feature, combined with a RANLUX feature, returns the outputs
  involved in a sparse linear relation among those kept by the generator: the
  only dimension accepted is the weight of the relation (3, 5, 8, 16, and 23 at
  the respective luxury levels).

- The `sirius64` feature for Zapparoli's Sirius64
  (<https://github.com/matteo65/Sirius64>).

### Changed

- The birthday-spacings test now reports the time of the sort and count of each
  spacing class.

- *p*-values are never printed as 0 or 1: tails smaller than 1e-307, including
  those that underflow, are printed as 1e-307 or 1 − 1e-307, and left tails so
  small that 1 − ε rounds to 1 are printed as 1 − ε also without `-p`.

- With at least 64 threads, progress lines report the phases following
  generation as `partition...` and `sort+count...` (or `sort+filter...`).

- The `Cell` trait has a new required method `low_u64`.

### Improved

- Checkpoints (`-c`) no longer merge each stage into a sorted accumulator:
  stages are stored as sorted runs, and the number of collisions is updated
  incrementally by counting the values of the new stage that do not occur in
  previous runs, in parallel. The merge, which was sequential and rewrote all
  points at each checkpoint, dominated long checkpointed runs.

- With at least 64 threads, parallel runners no longer sort a pass as a whole:
  the points are partitioned in place into buckets by a digit, and each bucket
  is sorted and processed on its own, in parallel. On many cores this is about
  twice as fast, as the global data movement of the multithreaded radix sort
  was mostly sequential.

- Each thread scans its samples in four interleaved ranges reached by
  jump-ahead, so that the latencies of the state transitions overlap; this
  makes generation up to 2.4 times faster for generators whose transition is a
  long dependency chain, such as multiply-with-carry generators.

- Tradeoff passes and decimation reject a sample as soon as its first
  offending output is drawn, skipping the computation of the remaining outputs
  of the tuple, which makes generation up to *t* times faster for generators
  whose output is a function of the state.

- Parallel runs now make the points of a pass contiguous by filling the gaps
  between thread regions with the points beyond the final count, instead of
  shifting the regions leftward, which is much faster.

### Fixed

- The combination of an MWC feature with lag one and `LACUNARY` did not pass
  `cargo clippy`.

## [0.3.2] - 2026-10-24

### New

- The `MWCX` feature, combined with an MWC generator feature, applies the
  scrambler X (the output digit xored with the carry of the same state) to the
  output of the generator.

- The `LACUNARY` feature, combined with an MWC generator feature with lag *k*,
  makes three-dimensional tests use the lacunary triples
  (*x*ₙ, *x*ₙ₊₁, *x*ₙ₊ₖ₊₁) of the generator.

- Features for the MWC multipliers suggested in "Scrambled Multiply-with-Carry
  Pseudorandom Number Generators" (<https://arxiv.org/abs/2610.27313>):
  `mwc_128_64_0xff6da236274e252e`, `mwc_192_64_0xff4e24dd418f5433`,
  `mwc_256_64_0xff32e7e2bdcb0a33`, and `mwc_128_32_0xffcccc66`.

## [0.3.1] - 2026-10-03

### Fixed

- The normal approximation introduced in 0.3.0 underestimated right tails
  (by a factor of up to 50 at six standard deviations) when the expected
  number of collisions is small. Collision tests whose variance is between 54%
  and 99% of the mean (density up to ≈ 0.46) now use a binomial approximation
  with the same mean and variance; the run header reports the approximation
  used. Sparse tests are unaffected.

- `--pass` is now incompatible with `-d`: under decimation the null
  distribution depends on the total number of points kept, so the share of a
  single pass cannot be computed.

### Changed

- `Null` now holds only the mean and the variance; the approximation is chosen
  when computing tails (`Null::kind`, `stats::null_tails`).

## [0.3.0] - 2026-09-29

### New

- Collision tests whose number of collisions has a variance smaller than its
  mean by more than 1% (density above ≈ 0.0075) now compute _p_-values against
  a normal distribution with the exact mean and variance of the occupancy
  problem, rather than against a Poisson distribution. The run header appends
  `(normal approximation, variance: …)` in this regime.

- Collision tests now accept densities up to 1.26 (it was 1).

- In the dense regime, `--pass` also prints the unit's variance share as a
  third `var=` column; the units are then recombined with a normal _p_-value
  whose mean and variance are the sums of the shares.

### Changed

- When `m` is omitted, the collision test now uses ⌊1.256431 · _k_⌋ points on
  _k_ cells (the density maximizing the variance of the number of collisions)
  instead of _k_ points.

- The library API now describes null distributions with the `Null` type:
  `stats::p_value` takes a `Null` instead of a Poisson mean,
  `common::test_lambda` has been replaced by `common::test_null`, and the test
  runners return a `Null` instead of a summed Poisson mean.

- The `prng` module documents the `try_skip` contract: it must succeed for
  every offset or fail for every offset, as the parallel runners probe the
  capability with `try_skip(0)`.

- The run header now states how the points were generated: “sequentially”, or
  “using _k_ parallel generators (jump-ahead|pre-scan)” under `-P`. This
  replaces the old “parallel <test> test (k CPUs, jump-ahead)” phrasing and
  makes the effect of `RAYON_NUM_THREADS` visible in every mode's output. Only
  generation is described, since sorting and counting use the Rayon pool either
  way.

- Parallel runs now report the balls-into-bins headroom as a percentage after
  the memory figure, as sequential runs already did. The allocation itself is
  unchanged; it was simply not being reported.

### Fixed

- Collision tests at densities close to 1 were judged against a Poisson
  distribution whose variance is almost four times the true one (as happens in
  TestU01), so their _p_-values clustered around 1/2 and they hardly ever
  rejected.

## [0.2.3] - 2026-07-28

### Changed

- Changes to documentation.

## [0.2.2] - 2026-07-23

### Changed

- License is now MIT or Apache.

## [0.2.1] - 2026-07-14

### Changed

- The parallel birthday-spacings spacing filter now runs on the Rayon global
  pool instead of raw threads, so `RAYON_NUM_THREADS` governs every parallel
  phase as documented.

### Fixed

- Under `--pass`, per-repetition progress lines no longer print a p-value
  conditioned on a single unit's point count, which was statistically
  meaningless (spuriously small for collisions, spuriously close to one for
  birthday spacings); they now report raw counts only.

- `t` is now validated to be at most 128: larger values silently truncated
  the cell-count computation, defeating the 2¹²⁸-cells check.

- Omitting `m` with very large cell spaces (or passing an `m` whose point
  count overflows the address space) now produces a clean command-line or
  allocation error instead of a panic.

- The parallel checkpoint runner no longer panics when a checkpoint stage is
  smaller than the thread count (pre-scan generators only).

## [0.2.0] - 2026-07-01

### Changed

- Removed unused logging code and dependencies.

- `-P`/`--parallel` is now a boolean flag: it enables parallel generation on the
  Rayon global thread pool, and the number of threads for every phase
  (generation, sorting, counting) is controlled by `RAYON_NUM_THREADS`.

- Improved option names.

## [0.1.0] - 2026-07-01

### New

- First release.
