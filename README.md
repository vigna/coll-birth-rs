# Large-scale collision and birthday-spacings tests for pseudorandom number generators

[![crates.io](https://img.shields.io/crates/v/coll-birth.svg)](https://crates.io/crates/coll-birth)
[![docs.rs](https://docs.rs/coll-birth/badge.svg)](https://docs.rs/coll-birth)
[![rustc](https://img.shields.io/badge/rustc-1.85+-red.svg)](https://rust-lang.github.io/rfcs/2495-min-rust-version.html)
[![CI](https://github.com/vigna/coll-birth-rs/actions/workflows/rust.yml/badge.svg)](https://github.com/vigna/coll-birth-rs/actions)
![license](https://img.shields.io/crates/l/coll-birth)
[![downloads](https://img.shields.io/crates/d/coll-birth)](https://crates.io/crates/coll-birth)
[![coveralls](https://coveralls.io/repos/github/vigna/coll-birth-rs/badge.svg?branch=main)](https://coveralls.io/github/vigna/coll-birth-rs?branch=main)

This crate implements two empirical tests for pseudorandom number generators
(PRNGs), the _collision test_ and the _birthday-spacings test_. While such tests
are implemented by batteries of tests such as [TestU01] (and, in fact, are very
easy to implement in a naive way), we implement new algorithmic techniques that
open the way to very large scale execution of these tests, even with a limited
amount of memory.

The tests draw the _u_ ≤ 64 − _s_ upper bits from the 64-bit PRNG output
shifted to the left by _s_, _t_ times, forming _t_-tuples of cell indices. If
_d_ < _u_ decimation bits are specified, only those tuples in which all elements
have the lower _d_ bits equal to zero are kept: the cell space has thus size
(2*ᵘ* ⁻ *ᵈ*)_ᵗ_.

The implementation uses scans and [radix sorting] to process the
output of the PRNG, using multiple cores if available.

The techniques implemented by this crate are described in detail in
“[Large-scale collision and birthday-spacings tests for pseudorandom
number generators by space/time tradeoffs]”, by Sebastiano Vigna.

Since the PRNG under test is selected at build time by a Cargo feature, the
documentation on [docs.rs] covers just one generator (`incr`). To read the
documentation of another generator, you can generate it locally with the
corresponding feature; note that you must also ask for private items, as many
generators are defined in private modules:

```text
cargo doc --no-deps --document-private-items -F ranlux_1 --open
```

For example, in this case the documentation of RANLUX is in the `ranlux`
submodule of the `prng` module.

# Space-time tradeoffs

The main novelty of this crate is the implementation of [_space-time tradeoffs_]
for the computation of the tests, borrowing standard techniques in database
and stream counting.

If _b_ ≤ _t_ · (_u_ − _d_) tradeoff bits are specified, the combined cell index
is partitioned into 2*ᵇ* contiguous value intervals by its top _b_ bits, and
each interval is processed in a pass, iterating multiple times over the PRNG
output. Both tests use the same top-bit partition. In the case of collisions,
equal points share their top bits, and they land in the same pass. In the case
of birthday spacings, a contiguous interval yields the correct distances within
a pass (with a fix at each interval border); the collisions between spacings are
then counted by a second level of tradeoff, this time based on the _lower_ _b_
bits of the spacings: the lower bits are balanced, while the top bits are not,
as spacings cluster near zero. As a result, the birthday-spacings test runs
(2*ᵇ*)² passes.

For simplicity of interaction with the tool, the main parameter to the tests is
_m_, the number of points kept in memory at the same time; each point takes a
memory location that, depending on _t_ · (_u_ − _d_), will be a [`u32`], a
[`u64`], or a [`u128`]. The number is approximate because tradeoff and
decimation add a little headroom, detailed at the end of this list.

The counts below, derived from _m_, are exact, except that decimation (which
makes the number of _kept_ tuples random) turns the point count into a mean:

- the number of points is _m_ · 2*ᵇ*;

- the number of samples scanned from the orbit of the generator is _m_ · 2*ᵇ* ·
  2*ᵗᵈ* (each _t_-tuple costs _t_ calls, and all of them are drawn whether or
  not the tuple is kept: this number is exact also under decimation);

- the number of calls to the generator for the collision test is _t_ ·
  _m_ · (2*ᵇ*)² · 2*ᵗᵈ*; the birthday-spacings test adds a further factor of 2*ᵇ*
  for its second level.

Note that the memory actually _allocated_ is a different quantity. In tradeoff
or decimation mode it exceeds _m_, to account for the balls-into-bins
variations: by less than one percent in large tests, but by much more in small
ones, where the variations are relatively larger. The excess is reported in the
run header as a percentage after the memory figure; in plain mode the memory is
exactly _m_. Moreover, the birthday-spacings test with a tradeoff keeps the
points of an interval and the spacings of a class in two separate buffers, and
thus it allocates about 2*m* locations.

The driver generates points from the selected PRNG, then sorts the resulting
cell indices and either counts collisions or measures the distribution of
birthday spacings. We compute _p_-values using [`cdflib`] and the exact mean and
variance of the count: we use a Poisson approximation when the variance is at
least 99% of the mean (always for birthday spacings), a binomial approximation
with the same mean and variance when it is at least 54% of the mean, and a
normal approximation otherwise. With 10⁴ points, the minimum, all tails out to
six standard deviations are within 25% of those of the exact distribution. Note
that [TestU01] uses the Poisson approximation up to density (points over cells)
1.0001, but at density 1 the Poisson variance is almost four times the true one.
The null distribution is computed using the number of points actually kept (this
is relevant under decimation, as the number of kept points is random). By
default, the density of a collision test is about 1.256431, the value that
maximizes the variance of the number of collisions, and it can be at most 1.26.

If multiple cores are available, an option can make the generation of the output
happen in parallel: the part of the orbit that needs to be generated is split
into segments, and each core generates a segment. If the PRNG supports skipping,
the starting states for each segment are computed using skipping. If no skipping
is available, parallel generation should be used only in case of tradeoffs, as even
with 2 processors and one tradeoff bit enumerating the relevant part of the
orbit to find the initial state of each segment breaks even, and with more
processors it becomes competitive.

Sorting and counting always run in parallel, and with `-P` so does generation.
All parallel phases use the [Rayon] global thread pool: you can customize the
number of threads for every phase with the environment variable
[`RAYON_NUM_THREADS`] (it defaults to the number of available cores). The run
header states how the points were generated, that is "sequentially", or "using k
parallel generators" followed by how each segment start was reached
(`jump-ahead` or `pre-scan`). In this way, the effect of [`RAYON_NUM_THREADS`]
on `-P` is visible in the output.

# Decimation

To the best of my knowledge, Melissa O'Neill has been the first to [propose
the use of decimation] to make a one-dimensional collision test most powerful
(but note that her new “birthday test” in the quoted reference is just the
standard collision test you can find in Knuth's TAoCP). Decimation increases the
number of expected collisions because the approximate mean of the distribution
in the sparse case is given by the square of the number of points divided by
twice the number of cells.

We extend the idea to _t_-dimensional tests. We consider only tuples in which
each of the _t_ numbers has its _d_ lower bits equal to zero, so tuples can
collide only among themselves, and the mean is multiplied by 2*ᵗᵈ* with respect
to an undecimated test. We also extend decimation to the birthday-spacings test.

Decimation can also in principle be applied by considering any subset of bits
being equal to any set of bit pattern, or more general mappings.

# Repetitions

The tests can be repeated multiple times: the statistics can be added together,
and then a single _p_-value is computed.

# Comparison of techniques

Given a budget of _m_ memory locations, a space-time tradeoff on _b_ bits,
decimation with 2*b*/_t_ bits per dimension, or performing 2*²ᵇ* repetitions
will use the same number of calls to the generator, and will end up comparing
against the same mean. The amount of sorted data is the number of memory
locations for the decimated test; the space-time tradeoff adds a factor of
2*ᵇ*, and repetitions add a factor of 2*²ᵇ*.

If there are no collisions, the _p_-values will be the same. However, if there
are too many collisions, different techniques will yield different statistics
and different _p_-values.

Empirically, it seems that the most powerful technique is space-time tradeoffs
(i.e., a standard collision test), followed by decimation, and finally
repetitions, in the sense that with the same amount of space and number of calls
to the generator one gets better _p_-values in this order. However, this might
depend on the generator, because space-time tradeoffs use the whole orbit under
examination, but decimation looks farther into the orbit. Moreover, space-time
tradeoffs are a technique to implement the collision and the birthday-spacings
tests, whereas decimation is a variant on the tests.

What is pretty clear is that repeating the tests is the most expensive and least
effective technique.

# Usage

The generator to test is selected at compilation time using [Cargo features]:
the available generators are listed in the [features section]. For example,

```text
cargo run -r -F splitmix -- 64 1 8000000000 -b 2 -p -P
Generator: SplitMix
Transparent huge pages: always [madvise] never
Seed: 0x0000000000000000
Running a 1-dimensional collision test using 20 parallel generators (jump-ahead) on the upper 64 bits of the full 64-bit output (32000000000 points, 64-bit cells, 8000000000 memory locations, 59.807 GiB RAM (+0.34%), tradeoff on 2 top bits over 4 passes)
u: 64 t: 1 cells: 18446744073709551616 expected collisions: 27.755575598712134
Pass 1/4: gen...[7.821s] sort...[23.389s] count...[1.048s], 7999983191 points, 0 collisions, p=0.9990306305409877; combined: 7999983191 points, 0 collisions, p=0.9990306305409877
Pass 2/4: gen...[7.804s] sort...[21.385s] count...[1.048s], 7999927485 points, 0 collisions, p=0.9990305368624458; combined: 15999910676 points, 0 collisions, p=1 − 9.39767956526281e-7
Pass 3/4: gen...[7.801s] sort...[22.010s] count...[1.047s], 8000029665 points, 0 collisions, p=0.999030708688019; combined: 23999940341 points, 0 collisions, p=1 − 9.109089151127042e-10
Pass 4/4: gen...[7.805s] sort...[22.035s] count...[1.048s], 8000059659 points, 0 collisions, p=0.9990307591204716; combined: 32000000000 points, 0 collisions, p=1 − 8.828901577425957e-13
0	p=1 − 8.828901577425957e-13
Test completed in 125.96 seconds
0	p=1 − 8.828901577425957e-13
```

will test SplitMix on 32 billion points using about 60 GiB of RAM, two tradeoff
bits and parallel generation (we could have obtained the same result using a
fourth of the RAM by choosing four tradeoff bits). Note that each tradeoff pass
is interpretable as a decimation, and each prefix of tradeoff passes as a
multi-pattern decimation, so corresponding _p_-values are output, helping to see
where the computation is going. Since we were expecting _p_-values close to one,
we used the pretty-printing option `-p` to switch to a more accurate display
when the result is close to one.

As we mentioned, since there are no collisions using decimation on 2*b*/_t_ bits
(here _t_ = 1, so 4 bits) per dimension (i.e., 128 billion undecimated points)
would give an essentially equivalent result:

```text
cargo run -r -F splitmix -- 64 1 8000000000 -d 4 -p -P
Generator: SplitMix
Transparent huge pages: always [madvise] never
Seed: 0x0000000000000000
Running a 1-dimensional collision test using 20 parallel generators (jump-ahead) on the upper 64 bits of the full 64-bit output (8000000000 points, 64-bit cells, 8000000000 memory locations, 59.807 GiB RAM (+0.34%), decimating 4 bits per dimension (~2⁴ candidate samples per kept sample))
u: 64 t: 1 cells: 1152921504606846976 expected collisions: 27.755575547961804 (effective cells after decimation: 2⁶⁰)
Pass 1/1: gen...[15.165s] sort...[23.472s] count...[1.048s], 7999985821 points, 0 collisions, p=1 − 8.829770712901635e-13
0	p=1 − 8.829770712901635e-13
Test completed in 41.40 seconds
0	p=1 − 8.829770712901635e-13
```

The minuscule difference in the _p_-value is due to the discrepancy between the
target number of decimated points (8 billions) and the actual number of
decimated points (7999985821) obtained from 128 billion points.

Also repeating the test 16 times on 8 billion points would be equivalent (as
1.7347 · 16 = 27.7552):

```text
cargo run -r -F splitmix -- 64 1 8000000000 -r 16 -p -P
Generator: SplitMix
Transparent huge pages: always [madvise] never
Seed: 0x0000000000000000
Running a 1-dimensional collision test using 20 parallel generators (jump-ahead) on the upper 64 bits of the full 64-bit output (8000000000 points, 64-bit cells, 8000000000 memory locations, 59.605 GiB RAM)
u: 64 t: 1 cells: 18446744073709551616 expected collisions: 1.7347234755091947
Pass 1/1: gen...[1.583s] sort...[23.321s] count...[1.048s], 8000000000 points, 0 collisions, p=0.8235510139931854
0	p=0.8235510139931854	combined: 0	p=0.8235510139931854
Pass 1/1: gen...[1.591s] sort...[23.477s] count...[1.048s], 8000000000 points, 0 collisions, p=0.8235510139931854
0	p=0.8235510139931854	combined: 0	p=0.968865755337167
[...]
Pass 1/1: gen...[1.580s] sort...[23.279s] count...[1.051s], 8000000000 points, 0 collisions, p=0.8235510139931854
0	p=0.8235510139931854	combined: 0	p=1 − 8.828901494125378e-13
Test completed in 444.07 seconds
0	p=1 − 8.828901494125378e-13
```

# Features

Exactly one _generator feature_ must be enabled (there is no default, and the
build fails with an explicit error if none is selected); two _modifier
features_, `MWCX` and `LACUNARY`, can be added to some generator features to
change which outputs are tested.

## Generator features

In the following table, “bits” is the number of output bits: generators with
fewer than 64 bits return their output in the upper bits, and *u* + *s* should
not exceed that number, as the remaining bits are zero (for RANLUX, this is
enforced). The last column specifies how the parallel generators of `-P` reach
their starting points: generators that can jump ahead do it at no cost, while
the others need a sequential pre-scan of the output.

| Feature                                                    | Generator                                                                           | Bits | `-P`       |
|:-----------------------------------------------------------|:------------------------------------------------------------------------------------|-----:|:-----------|
| `splitmix`                                                 | [SplitMix]: a counter with golden-ratio increment followed by a mixing function     |   64 | jump-ahead |
| `sirius64`                                                 | Zapparoli's [Sirius64]: a counter with golden-ratio increment followed by a mixing function |   64 | jump-ahead |
| `wyrand`                                                   | [WyRand]: a counter followed by a folded 64×64 → 128 bit multiplication             |   64 | jump-ahead |
| `MSWS-CTR`                                                 | Widynski's [Squares] (64-bit output, five rounds) with key `0x9e3779b97f4a7c15`: a counter-based version of his [middle-square Weyl-sequence generator] |   64 | jump-ahead |
| `xoroshiro128pp`                                           | Blackman and Vigna's [xoroshiro128++], with a state expanded from the seed by SplitMix |   64 | jump-ahead |
| `romuduo`, `romuduojr`, `romutrio`                         | Overton's [Romu] generators RomuDuo, RomuDuoJr, and RomuTrio                        |   64 | pre-scan   |
| `romutrio32`                                               | Overton's [Romu] generator RomuTrio32                                               |   32 | pre-scan   |
| `lcg_32_32_0xec65035`, `lcg_32_32_0x915f77f5`              | The affine congruential generator *x* ↦ *ax* + 1 mod 2³²                            |   32 | jump-ahead |
| `lcg_64_64_0xa5b9ee81534fa94d`, `lcg_64_64_0xd1342543de82ef95`, `lcg_64_64_0x5851f42d4c957f2d`, `lcg_64_64_0x27bb2ee687b0b0fd`, `lcg_64_64_0x2c6fe96ee78b6955`, `lcg_64_64_0x369dea0f31a53f85` | The affine congruential generator *x* ↦ *ax* + 1 mod 2⁶⁴ |   64 | jump-ahead |
| `mwc_128_64_0xff96d28c3f3329da`, `mwc_128_64_0xffebb71d94fcdaf9`, `mwc_128_64_0xff6da236274e252e` | A multiply-with-carry generator with 64-bit digits and lag 1 |   64 | jump-ahead |
| `mwc_192_64_0xffa04e67b3c95d86`, `mwc_192_64_0xff4e24dd418f5433` | A multiply-with-carry generator with 64-bit digits and lag 2                  |   64 | jump-ahead |
| `mwc_256_64_0xfff62cf2ccc0cdaf`, `mwc_256_64_0xff32e7e2bdcb0a33` | A multiply-with-carry generator with 64-bit digits and lag 3                  |   64 | jump-ahead |
| `mwc_128_32_0xfffea2df`, `mwc_128_32_0xffcccc66`           | A multiply-with-carry generator with 32-bit digits and lag 3                        |   32 | jump-ahead |
| `ranlux_0`, `ranlux_1`, `ranlux_2`, `ranlux_3`, `ranlux_4` | [RANLUX] at the given luxury level (see [below])                                    |   24 | jump-ahead |
| `incr`                                                     | A counter (*x* ↦ *x* + 1), useful only for sanity checks and as a baseline          |   64 | jump-ahead |

The names of the features of congruential and multiply-with-carry generators
have the form `lcg_S_W_A` and `mwc_S_W_A`, where `S` is the number of bits of
state, `W` is the number of bits of output, and `A` is the multiplier; the
output of a congruential generator is its whole state, whereas that of a
multiply-with-carry generator is the most recent digit of its state. The
multipliers `0xff6da236274e252e`, `0xff4e24dd418f5433`, `0xff32e7e2bdcb0a33`,
and `0xffcccc66` are those suggested in “[Scrambled Multiply-with-Carry
Pseudorandom Number Generators]”; `0xff96d28c3f3329da` has a particularly bad
figure of merit *f*₃ (about 9.17 · 10⁻⁹), and `0xa5b9ee81534fa94d` a
particularly good figure of merit *f*₂ (see the [example below]).

## Modifier features

Modifier features do not select a generator: they must be combined with a
generator feature of the right kind, or the build fails with an explicit error.
The name printed in the `Generator:` line reflects the modifiers in use.

- `MWCX` can be combined with any `mwc_*` feature to apply the scrambler X,
  which xors the output digit with the carry of the same state, as in [Thomas's
  MWC64X]:

  ```text
  cargo run -r -F mwc_192_64_0xff4e24dd418f5433,MWCX -- 36 3 2000000000 -B -P -b 6
  ```

- `LACUNARY` can be combined with any `mwc_*` feature (and with `MWCX`) to test
  the lacunary triples (*x*ₙ, *x*ₙ₊₁, *x*ₙ₊ₖ₊₁) of a generator with lag *k*:
  from each block of *k* + 2 consecutive outputs, the generator returns those of
  index 0, 1, and *k* + 1. A three-dimensional test (the only one accepted) will
  then build each point from a lacunary triple:

  ```text
  cargo run -r -F mwc_192_64_0xff4e24dd418f5433,LACUNARY -- 36 3 2000000000 -B -P -b 6
  ```

- `LACUNARY` can also be combined with any `ranlux_*` feature: in this case, the
  generator returns the outputs involved in a sparse linear relation among those
  kept by RANLUX, and the only dimension accepted is the weight of the relation,
  that is, 3, 5, 8, 16, and 23 for luxury levels 0 to 4 (see [below]).

# Adding your own generator

To add a new generator, add a feature in `Cargo.toml` (it must enable the
internal `_prng` feature, as the existing ones do) and a corresponding `Prng`
type in the [`prng`] module: a `Copy` type with a `NAME` constant and the
methods `new`, `next_u64`, and [`try_skip`]. The latter must succeed for every
offset or for none: a generator that cannot jump ahead always returns an error
(see the [`prng`] module documentation).

# Example: WyRand

[WyRand] is a simple 64-bit generator with 64 bits of state. It increments a
counter and applies a hash using ideas from [Wyhash]. While the generator passes
all common statistical tests, the hash is not sufficient to hide the bias from a
large-scale collision test:

```text
cargo run -r -F wyrand -- 64 1 8000000000 -b 3 -P
Generator: wyrand
Transparent huge pages: always [madvise] never
Seed: 0x0000000000000000
Running a 1-dimensional collision test using 20 parallel generators (jump-ahead) on the upper 64 bits of the full 64-bit output (64000000000 points, 64-bit cells, 8000000000 memory locations, 59.807 GiB RAM (+0.34%), tradeoff on 3 top bits over 8 passes)
u: 64 t: 1 cells: 18446744073709551616 expected collisions: 111.0223023323856
Pass 1/8: gen...[7.636s] sort...[23.332s] count...[1.047s], 8000083095 points, 28 collisions, p=0.0005575160148976676; combined: 8000083095 points, 28 collisions, p=0.0005575160148976676
Pass 2/8: gen...[7.359s] sort...[21.402s] count...[1.047s], 8000011384 points, 20 collisions, p=0.07162240780462378; combined: 16000094479 points, 48 collisions, p=0.0003042040178853015
[...]
Pass 8/8: gen...[7.368s] sort...[22.753s] count...[1.052s], 8000119446 points, 22 collisions, p=0.026591939215130665; combined: 64000000000 points, 222 collisions, p=1.2959913978087028e-20
222	p=1.2959913978087028e-20
Test completed in 249.28 seconds
222	p=1.2959913978087028e-20
```

# Example: an affine congruential generator that is _too good_

Multipliers for affine congruential generators (ACGs, commonly known as linear
congruential generators, or LCGs, even if their map is _affine_, not _linear_)
are judged on the basis of the _spectral test_, which computes the distance
between hyperplanes spanned by vectors of consecutive outputs. It is a staple of
the literature on the topic since the 60's that you should strive for the
smallest possible distance, to which one associates a large _figure of merit_. A
large body of research has studied spectral scores, and studied how to obtain
multipliers with large figures of merit.

Much less known is that figures of merit have little to do with the randomness
of the output of the generator: they describe its _uniformity_. If a multiplier
is mediocre, outputs cluster, and the generator fails a collision test because
too many outputs end up in the same cell.

However, if you can run a large-scale collision test, a good multiplier will
fail, too. Its outputs are spread _more evenly_ than random outputs would be,
and there are too few collisions:

```text
cargo run -r -F lcg_64_64_0xa5b9ee81534fa94d -- 32 2 8000000000 -b 3 -p -P
Generator: LCG64 (0xa5b9ee81534fa94d)
Transparent huge pages: always [madvise] never
Seed: 0x0000000000000000
Running a 2-dimensional collision test using 20 parallel generators (jump-ahead) on the upper 32 bits of the full 64-bit output (64000000000 points, 64-bit cells, 8000000000 memory locations, 59.807 GiB RAM (+0.34%), tradeoff on 3 top bits over 8 passes)
u: 32 t: 2 cells: 18446744073709551616 expected collisions: 111.0223023323856
Pass 1/8: gen...[8.438s] sort...[23.491s] count...[1.048s], 8000076053 points, 3 collisions, p=0.9994770836776423; combined: 8000076053 points, 3 collisions, p=0.9994770836776423
Pass 2/8: gen...[8.563s] sort...[21.449s] count...[1.047s], 8000194725 points, 4 collisions, p=0.9980257653489827; combined: 16000270778 points, 7 collisions, p=1 − 2.9280185095831245e-6
[...]
Pass 8/8: gen...[8.351s] sort...[22.729s] count...[1.049s], 8000186794 points, 2 collisions, p=0.9998955967799726; combined: 64000000000 points, 16 collisions, p=1 − 1.804698905648335e-29
16	p=1 − 1.804698905648335e-29
Test completed in 257.45 seconds
16	p=1 − 1.804698905648335e-29
```

The multiplier, for 64-bit ACGs with 64 bits of state, has been found during the
large-scale search that [Guy Steele and I conducted to improve spectral
coefficients]. Its *f*₂ figure of merit is a whopping 0.977689, which is almost
perfect. Nonetheless, the generator fails catastrophically to reproduce the
right number of collisions for pairs of consecutive outputs: 16 instead of 111.
Note that without space-time tradeoffs the test would require almost 480 GiB of
RAM.

This observation is not new: L'Ecuyer, Simard, and Wegenkittl [report similar
considerations], but their generators have a period of at most about 2⁴⁰ (and
their published collision tests stop at 2³⁰), while we can test a realistic
generator.

# Example: multiply-with-carry generators

Marsaglia's multiply-with-carry generators are very fast generators with
arbitrarily large periods. While they pass most typical statistical tests (in
fact, with sufficient state, all tests), it is known that [their output is
tightly coupled with that of a linear congruential generator with large prime
modulus] (an actual _linear_ congruential generator, not an _affine_ one,
sometimes called a _multiplicative_ generator because of the confusion between
linear and affine generators discussed above). Spectral analysis shows that such
generators have inherently bad figures of merit *f*₃, but obtaining concrete
failures in statistical test is not easy due to the large state space. However,
we can find bias using birthday spacings in a 64-bit MWC with 128 bits of state
(the multiplier is the one suggested in “[Scrambled Multiply-with-Carry
Pseudorandom Number Generators]”):

```text
cargo run -r -F mwc_128_64_0xff6da236274e252e -- 36 3 2000000000 -B -P -b 6
Generator: MWC128 (0xff6da236274e252e)
Transparent huge pages: always [madvise] never
Seed: 0x0000000000000000
Running a 3-dimensional birthday-spacings test using 20 parallel generators (jump-ahead) on the upper 36 bits of the full 64-bit output (128000000000 points, 128-bit cells, 2000000000 memory locations, 59.853 GiB RAM (+0.42%), tradeoff on 6 top bits over 64 value intervals x 64 spacing classes)
u: 36 t: 3 cells: 324518553658426726783156020576256 expected collisions: 1.6155871338926322
Rep 1/1: 64 value intervals x 64 spacing classes
  Class 1/64, interval 1/64: gen...[16.426s] sort...[10.267s] filter...[1.074s], 2000070512 points
  Class 1/64, interval 2/64: gen...[16.791s] sort...[10.852s] filter...[1.075s], 2000003810 points
[...]
  Class 64/64, interval 64/64: gen...[16.354s] sort...[12.955s] filter...[1.073s], 2000060152 points
  Class 64/64, spacings: sort...[12.039s] count...[0.527s]
  Class 64/64 done: [1942.520s], 2000020305 spacings, 0 collisions, p=0.5; combined: 81 collisions, p=2.621487773551253e-105
[124220.704s] 81	p=2.621487773551253e-105
Test completed in 124222.77 seconds
81	p=2.621487773551253e-105
```

Our test can detect the bias on a standard workstation. In this case, running
the test in a naïve way would require about 1.9 TiB of RAM.

# Example: RANLUX

[RANLUX] (see also [Lüscher's page]) is the [subtract-with-borrow generator]
*x*ₙ = (*x*ₙ₋₁₀ − *x*ₙ₋₂₄ − *c*ₙ₋₁) mod 2²⁴, where the borrow *c*ₙ is 1 if
*x*ₙ₋₁₀ − *x*ₙ₋₂₄ − *c*ₙ₋₁ < 0, and 0 otherwise, with a decimation: from each
block of *p* outputs, only the first 24 are kept, where *p* is determined by the
_luxury level_. It is, again, a linear congruential generator in disguise, with
modulus 2⁵⁷⁶ − 2²⁴⁰ + 1 and multiplier 2⁻²⁴ (i.e., the modular inverse of 2²⁴).
Thus, linear relations with small coefficients among its outputs exist at every
level: decimation does not remove them, but it hides those involving discarded
outputs. The ones that are left are longer and have larger coefficients, but
they can still be found by lattice reduction, and the search is helped by the
fact that *z*²⁴ − *z*¹⁴ + 1 is a polynomial in *z*², which implies that there
are relations with small coefficients among outputs of the same parity.
Relations with the following weights and largest coefficients exist among kept
outputs:

| Level |   *p* | Weight | Largest coefficient |
|------:|------:|-------:|--------------------:|
|     0 |    24 |      3 |                   1 |
|     1 |    48 |      5 |                   1 |
|     2 |    97 |      8 |                   4 |
|     3 |   223 |     16 |                  23 |
|     4 |   389 |     23 |                 115 |

The points built from the outputs of such a relation lie on a family of parallel
hyperplanes, but a test can see them only if *u* is large with respect to the
logarithm of the norm of the coefficients. The `LACUNARY` feature returns such
points: the corresponding tests are _targeted_, that is, they know where to
look, and where blocks start. The _direct_ tests, instead, use the generator as
it is, without `LACUNARY`, on consecutive outputs. With *t* = 48 a tuple covers
two blocks of kept outputs, and it sees all relations between the blocks at once
(at level 0 nothing is discarded, and *t* = 25 is enough). These are the results
with seed zero, one failure for each level and kind of tuples:

| Level | Tuples   | Test       | *u* | *t* | Points | Expected | Observed | *p*-value |
|------:|:---------|:-----------|----:|----:|-------:|---------:|---------:|:----------|
|     0 | Direct   | Collisions |   2 |  25 |    10⁹ |      444 |      892 | 5.85e-78  |
|     0 | Lacunary | Birthday   |  17 |   3 |    10⁶ |      111 |   785436 | ≤ 1e-307  |
|     1 | Direct   | Collisions |   1 |  48 |    10⁹ |     1776 |     2026 | 3.64e-9   |
|     1 | Lacunary | Collisions |   8 |   5 |    10⁷ |       45 |     4954 | ≤ 1e-307  |
|     2 | Lacunary | Collisions |   6 |   8 |    10⁸ |       18 |      194 | 4.09e-127 |
|     3 | Lacunary | Birthday   |   6 |  16 |    2³⁸ |    65536 |    67147 | 1.85e-10  |

Here *p* ≤ 1e-307 means that the tool printed 1e-307, its smallest *p*-value,
which stands for any value at most 1e-307, including those that underflowed
(similarly, 1 − 1e-307 stands for any value at least 1 − 1e-307). The tests at
levels 0–2 take less than 20 seconds each on a 20-thread workstation. For example:

```text
cargo run -r -F ranlux_1,LACUNARY -- 8 5 10000000 -P
Generator: RANLUX (luxury level 1, p = 48), lacunary tuples (0, 10, 14, 48, 58)
Transparent huge pages: always [madvise] never
Seed: 0x0000000000000000
Running a 5-dimensional collision test using 20 parallel generators (jump-ahead) on the upper 8 bits of the full 64-bit output (10000000 points, 64-bit cells, 10000000 memory locations, 0.075 GiB RAM)
u: 8 t: 5 cells: 1099511627776 expected collisions: 45.4745926780923
Pass 1/1: gen...[0.127s] sort...[0.020s] count...[0.002s], 10000000 points, 4954 collisions, p=1e-307
4954	p=1e-307
Test completed in 0.15 seconds
4954	p=1e-307
```

Thus, luxury levels 0 and 1 fail direct tests, and luxury levels 2 and 3 fail
targeted tests. A direct failure at level 2 appears to be out of reach: by our
estimates, the most promising direct test (birthday spacings with *u* = 2 and
*t* = 48) would need about 2⁴² points, whereas on that grid the Poisson
approximation of the test is reliable for fewer than 2⁴⁰ points (the tool,
following [TestU01], accepts no more); moreover, the run would take about ten
years on a 192-core machine with 752 GiB of RAM using a space-time tradeoff.
The test at luxury level 3, the default, needs a space-time tradeoff, too
(`cargo run -r -F ranlux_3,LACUNARY -- 6 16 17179869184 -B -b 4 -P`), and took
2.4 days and 514 GiB of RAM on a 192-core machine; direct tests cannot see the
relation at level 3, as it spans 46 kept outputs. Luxury level 4 has not been
tested, and its coefficients require more than 128 bits of cell index.

# Acknowledgments

I would like to thank [Alexey Voskov] for a [very interesting discussion] that
stimulated me to investigate space-time tradeoffs and publish this crate, and
[Reiner Pope] for a fruitful discussion about [WyRand].

[Large-scale collision and birthday-spacings tests for pseudorandom number generators by space/time tradeoffs]: https://vigna.di.unimi.it/papers.php#VigLSCBSTPNGSTT
[`cdflib`]: https://crates.io/crates/cdflib
[RANLUX]: https://doi.org/10.1016/0010-4655(94)90232-1
[Lüscher's page]: https://luscher.web.cern.ch/luscher/ranlux/
[Thomas's MWC64X]: https://web.archive.org/web/20240702142320/https://cas.ee.ic.ac.uk/people/dt10/research/rngs-gpu-mwc64x.html
[subtract-with-borrow generator]: https://doi.org/10.1214/aoap/1177005878
[docs.rs]: https://docs.rs/coll-birth
[radix sorting]: https://docs.rs/voracious_radix_sort/latest/voracious_radix_sort/
[Cargo features]: https://doc.rust-lang.org/cargo/reference/features.html
[Rayon]: https://docs.rs/rayon/latest/rayon/
[`RAYON_NUM_THREADS`]: https://docs.rs/rayon/latest/rayon/struct.ThreadPoolBuilder.html#method.num_threads
[`u32`]: https://doc.rust-lang.org/std/primitive.u32.html
[`u64`]: https://doc.rust-lang.org/std/primitive.u64.html
[`u128`]: https://doc.rust-lang.org/std/primitive.u128.html
[`try_skip`]: https://docs.rs/coll-birth/latest/coll_birth/prng/struct.Prng.html#method.try_skip
[below]: #example-ranlux
[features section]: #features
[example below]: #example-an-affine-congruential-generator-that-is-too-good
[SplitMix]: https://doi.org/10.1145/2660193.2660195
[Sirius64]: https://github.com/matteo65/Sirius64
[Romu]: https://arxiv.org/abs/2002.11331
[xoroshiro128++]: https://prng.di.unimi.it/xoroshiro128plusplus.c
[Squares]: https://arxiv.org/abs/2004.06278
[middle-square Weyl-sequence generator]: https://arxiv.org/abs/1704.00358
[Scrambled Multiply-with-Carry Pseudorandom Number Generators]: https://arxiv.org/abs/2610.27313
[`prng`]: https://docs.rs/coll-birth/latest/coll_birth/prng/index.html
[WyRand]: https://github.com/wangyi-fudan/wyhash
[WyHash]: https://github.com/wangyi-fudan/wyhash
[very interesting discussion]: https://github.com/alvoskov/SmokeRand/issues/24
[propose the use of decimation]: https://www.pcg-random.org/posts/birthday-test.html
[Guy Steele and I conducted to improve spectral coefficients]: https://doi.org/10.1002/spe.3030
[their output is tightly coupled with that of a linear congruential generator with large prime modulus]: https://www.jstor.org/stable/2153884
[_space-time tradeoffs_]: https://doi.org/10.1137/0220017
[TestU01]: https://doi.org/10.1145/1268776.1268777
[Alexey Voskov]: https://github.com/alvoskov
[Reiner Pope]: https://github.com/reinerp
[report similar considerations]: https://doi.org/10.1137/S1064827598349033