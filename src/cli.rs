/*
 * SPDX-FileCopyrightText: 2026 Sebastiano Vigna
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

//! Command-line argument definitions.

use clap::Parser;

#[derive(Parser, Debug)]
#[command(
    author,
    version,
    about = "Runs a collision or birthday-spacings test; use RAYON_NUM_THREADS to customize the number of threads.",
    next_line_help = true,
    max_term_width = 100
)]
pub struct Args {
    /// Number of upper bits used, that is, log₂ of the number of subdivisions per dimension.​
    pub u: usize,

    /// The dimension of the test; the cell count is (2ᵘ ⁻ ᵈ)ᵗ.​
    pub t: usize,

    /// Number of points kept in memory at a time (the birthday-spacings test
    /// with a tradeoff keeps also as many spacings): the number of points of
    /// the test is m · 2ᵇ (approximate when decimating), and the number of
    /// calls to the generator is t · m · (2ᵇ)² · 2ᵗᵈ (t · m · (2ᵇ)³ · 2ᵗᵈ for
    /// birthday spacings); by default, the number of points is ⌊1.256431 · k⌋
    /// for collisions on k cells (at most 1.26 · k are accepted) and ⌊k⁵ᐟ¹² /
    /// (2r)¹ᐟ³⌋, which is also the maximum, for birthday spacings with r
    /// repetitions; there must be at least 10⁴ points, and m is required when
    /// decimating.​
    pub m: Option<usize>,

    /// Left-shift the PRNG output by this many bits before extracting cell indices.​
    #[arg(short, long = "shift", default_value_t = 0)]
    pub s: usize,

    /// Use a time-space tradeoff on the top b bits of the combined index (1 ≤ b
    /// ≤ t · (u − d)): with respect to a test without tradeoff on the same
    /// points, it uses 2ᵇ times less space, and 2ᵇ times as many calls to the
    /// generator for collisions, (2ᵇ)² for birthday spacings.​
    #[arg(short = 'b', long, value_name = "b")]
    pub tradeoff_bits: Option<usize>,

    /// Use decimation to keep only tuples in which every coordinate's lowest d
    /// bits (1 ≤ d < u) are zero; a fixed number m · 2ᵇ · 2ᵗᵈ samples are
    /// scanned, keeping about m · 2ᵇ.​
    #[arg(short = 'd', long, value_name = "d")]
    pub decimation_bits: Option<usize>,

    /// Print progressive p-values at ⌊√(2ᵗᵈ)⌋ uniform checkpoints; requires -d,
    /// is incompatible with -b and -B, and works with -P.​
    #[arg(
        short = 'c',
        long,
        requires = "decimation_bits",
        conflicts_with = "tradeoff_bits"
    )]
    pub checkpoints: bool,

    /// Run the birthday-spacings test instead of the collision test.​
    #[arg(short = 'B', long)]
    pub birthday_spacings: bool,

    /// Number of independent repetitions.​
    #[arg(short, long, default_value_t = 1)]
    pub reps: usize,

    /// PRNG seed; accepts decimal, or a 0x/0o/0b prefix for hexadecimal, octal, or binary (underscores may separate digits).​
    #[arg(short = 'S', long, default_value_t = 0, value_parser = parse_u64)]
    pub seed: u64,

    /// Print p-values close to 1 in the form `1 − ε`.​
    #[arg(short = 'p', long)]
    pub pretty_p: bool,

    /// Generate data in parallel: the orbit is split into contiguous segments,
    /// one generated per thread; jump-capable generators jump to each segment
    /// start, others reach it with a sequential pre-scan; this setting is
    /// detrimental if the generator is not jump-capable and there are no
    /// tradeoff bits.​
    #[arg(short = 'P', long)]
    pub parallel: bool,

    /// Run only tradeoff unit K (0-based: a value interval for collisions, a
    /// spacing class for birthday spacings) and print its count and its share of
    /// the null distribution, so that units can be run separately and
    /// recombined; requires -b, and is incompatible with -d.​
    #[arg(long, value_name = "K", conflicts_with = "decimation_bits")]
    pub pass: Option<u64>,
}

impl Args {
    /// The number of top tradeoff bits b (0 when `--tradeoff-bits` is absent). Used by
    /// both the collision and birthday-spacings tests.
    pub fn tradeoff_bits(&self) -> usize {
        self.tradeoff_bits.unwrap_or(0)
    }

    /// Validates argument combinations, reporting inconsistencies through
    /// [`Args::die`] in clap's own error style.
    pub fn validate(&self) {
        if self.t < 1 {
            Self::die("t must be at least 1");
        }
        if self.u < 1 {
            Self::die("u must be at least 1");
        }
        // Without repetitions there is no test, but the final line would
        // nonetheless report a p-value.
        if self.reps < 1 {
            Self::die("--reps must be at least 1");
        }
        // The generator returns lacunary tuples, and only a test of the same
        // dimension builds each point from one of them.
        if cfg!(feature = "LACUNARY") && self.t != crate::prng::LACUNARY_DIM {
            Self::die(&format!(
                "t ({}) must be {} with the LACUNARY feature, which returns lacunary tuples of \
                 that length",
                self.t,
                crate::prng::LACUNARY_DIM
            ));
        }
        // Since u - d >= 1, any t > 128 makes the cell count 2^((u-d)·t) exceed
        // 2^128. Note that rejecting it here also keeps the `t as u32` cast in
        // main() and the t·(u - d) product below from silently truncating or
        // wrapping for absurd values of t, which would defeat the cell-count
        // check.
        if self.t > 128 {
            Self::die(&format!(
                "t ({}) must be at most 128 (the cell count would exceed 2¹²⁸)",
                self.t
            ));
        }
        // We check the shift before computing 64 - self.s because an
        // out-of-range shift would underflow the usize subtraction (and we
        // would silently accept the value, and later panic or extract garbage).
        if self.s >= 64 {
            Self::die(&format!("shift ({}) must be less than 64", self.s));
        }
        if self.u > 64 - self.s {
            Self::die(&format!(
                "u ({}) can be at most 64 - shift ({})",
                self.u,
                64 - self.s
            ));
        }
        // Outputs have 24 bits. Further bits are zero, and points would
        // collapse onto a fraction of the cells, simulating a failure of the
        // generator.
        if cfg!(feature = "_ranlux") && self.u + self.s > 24 {
            Self::die(&format!(
                "u ({}) can be at most 24 - shift ({}) with RANLUX, whose outputs have 24 bits",
                self.u,
                24usize.saturating_sub(self.s)
            ));
        }
        let d = self.decimation_bits.unwrap_or(0);
        // We validate d before using u - d below because an out-of-range d
        // would underflow the tradeoff bound.
        if self.decimation_bits.is_some() {
            if self.m.is_none() {
                Self::die("--decimation-bits requires an explicit m");
            }
            if d < 1 {
                Self::die("--decimation-bits d must be at least 1");
            }
            if d >= self.u {
                Self::die(&format!(
                    "--decimation-bits d ({}) must be less than u ({})",
                    d, self.u
                ));
            }
        }
        if let Some(b) = self.tradeoff_bits {
            if b < 1 {
                Self::die("--tradeoff-bits b must be at least 1");
            }
            if b > self.t * (self.u - d) {
                Self::die(&format!(
                    "--tradeoff-bits b ({}) must be at most t·(u - d) ({})",
                    b,
                    self.t * (self.u - d)
                ));
            }
            // The number of passes is 2ᵇ, and it must fit in a u64; moreover, b
            // >= 64 describes a wholly infeasible run (at least 2⁶⁴ passes).
            // Note that this bound keeps every `1u64 << b` (validation, the
            // --pass share, the runners) from overflowing.
            if b >= 64 {
                Self::die(&format!("--tradeoff-bits b ({b}) must be less than 64"));
            }
        }
        if self.checkpoints && self.birthday_spacings {
            Self::die("--checkpoints is incompatible with --birthday-spacings");
        }
        if let Some(k) = self.pass {
            match self.tradeoff_bits {
                None => Self::die("--pass requires -b (--tradeoff-bits)"),
                Some(b) => {
                    let num_passes = 1u64 << b;
                    if k >= num_passes {
                        Self::die(&format!(
                            "--pass K ({}) must be less than 2ᵇ ({})",
                            k, num_passes
                        ));
                    }
                }
            }
        }
    }

    /// Reports an argument error in clap's own style (message plus usage
    /// footer) and exits with status 2, indistinguishable from clap's native
    /// diagnostics. It is also used by `main` for constraints that involve
    /// derived quantities (point counts, cell counts) instead of raw arguments.
    pub fn die(msg: &str) -> ! {
        use clap::CommandFactory;
        Args::command()
            .error(clap::error::ErrorKind::ValueValidation, msg)
            .exit()
    }

    /// Resolved parallel generation width: [`None`] for sequential generation,
    /// [`Some(n)`][Some] with `n` the [Rayon] pool size (governed by
    /// [`RAYON_NUM_THREADS`]) when `--parallel` is set.
    ///
    /// [Rayon]: https://docs.rs/rayon/latest/rayon/
    /// [`RAYON_NUM_THREADS`]: https://docs.rs/rayon/latest/rayon/struct.ThreadPoolBuilder.html#method.num_threads
    pub fn parallel_cpus(&self) -> Option<usize> {
        if self.parallel {
            Some(crate::util::parallelism())
        } else {
            None
        }
    }
}

/// Parses an unsigned 64-bit integer in decimal, or in hexadecimal, octal, or
/// binary when prefixed with `0x`, `0o`, or `0b` (case-insensitive).
/// Underscores are allowed as digit separators (e.g. `0xDEAD_BEEF`).
fn parse_u64(value: &str) -> Result<u64, String> {
    let trimmed = value.trim();
    let (radix, digits) = match trimmed.get(..2) {
        Some("0x") | Some("0X") => (16, &trimmed[2..]),
        Some("0o") | Some("0O") => (8, &trimmed[2..]),
        Some("0b") | Some("0B") => (2, &trimmed[2..]),
        _ => (10, trimmed),
    };
    let digits: String = digits.chars().filter(|&c| c != '_').collect();
    if digits.is_empty() {
        return Err(format!("invalid integer: {value:?}"));
    }
    u64::from_str_radix(&digits, radix).map_err(|e| format!("invalid integer {value:?}: {e}"))
}
