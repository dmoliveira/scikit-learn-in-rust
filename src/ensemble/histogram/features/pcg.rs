//! The subset of NumPy 2.3.5's default_rng needed for feature indices:
//! one 32-bit seed, PCG XSL RR 128/64, and uniformly bounded integers.
//! See numpy/random/{bit_generator.pyx,src/pcg64,src/distributions}.

fn fold(x: u32) -> u32 {
    x ^ (x >> 16)
}

// SeedSequence diffuses a single, zero-padded entropy word through a
// four-word pool. Mixing is in place: later sources include earlier edits.
fn expand(seed: u32) -> [u128; 2] {
    let mut key = 0x43b0_d7e5_u32;
    let mut hash = |word: u32| {
        let x = word ^ key;
        key = key.wrapping_mul(0x931e_8875);
        fold(x.wrapping_mul(key))
    };
    let mut pool = [seed, 0, 0, 0].map(&mut hash);
    for i in 0..4 {
        let source = pool[i];
        for (j, word) in pool.iter_mut().enumerate() {
            if i != j {
                let left = word.wrapping_mul(0xca01_f9dd);
                let right = hash(source).wrapping_mul(0x4973_f715);
                *word = fold(left.wrapping_sub(right));
            }
        }
    }
    // Little-endian 32-bit pairs make each u64. PCG takes the high u64 first.
    let mut key = 0x8b51_f9dd_u32;
    std::array::from_fn(|_| {
        let [a, b, c, d] = pool.map(|word| {
            let x = word ^ key;
            key = key.wrapping_mul(0x58f3_8ded);
            u128::from(fold(x.wrapping_mul(key)))
        });
        b << 96 | a << 64 | d << 32 | c
    })
}

pub(super) struct Pcg64 {
    state: u128,
    increment: u128,
    spare: Option<u32>,
}

impl Pcg64 {
    pub(super) fn new(seed: u32) -> Self {
        let [initial, stream] = expand(seed);
        let increment = (stream << 1) | 1;
        let mut rng = Self {
            state: initial.wrapping_add(increment),
            increment,
            spare: None,
        };
        rng.advance();
        rng
    }

    fn advance(&mut self) {
        self.state = self
            .state
            .wrapping_mul(0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645)
            .wrapping_add(self.increment);
    }

    fn next64(&mut self) -> u64 {
        self.advance();
        let bits = (self.state >> 64) as u64 ^ self.state as u64;
        bits.rotate_right((self.state >> 122) as u32)
    }

    fn next32(&mut self) -> u32 {
        if let Some(word) = self.spare.take() {
            return word;
        }
        let bits = self.next64();
        self.spare = Some((bits >> 32) as u32);
        bits as u32
    }

    /// Draw from 0..=last. Multiply high, rejecting the short interval at
    /// the bottom (Lemire). A singleton consumes no word, even in a shuffle.
    pub(super) fn index(&mut self, last: usize) -> usize {
        if last == 0 {
            return 0;
        }
        if let Ok(last) = u32::try_from(last) {
            let Some(n) = last.checked_add(1) else {
                return self.next32() as usize;
            };
            loop {
                let product = u64::from(self.next32()) * u64::from(n);
                let low = product as u32;
                if low >= n || low >= n.wrapping_neg() % n {
                    return (product >> 32) as usize;
                }
            }
        }
        // The upper bound is a column index, strictly below usize::MAX.
        let n = last as u64 + 1;
        loop {
            let product = u128::from(self.next64()) * u128::from(n);
            if product as u64 >= n.wrapping_neg() % n {
                return (product >> 64) as usize;
            }
        }
    }
}
