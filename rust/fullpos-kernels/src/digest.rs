//! Fast 4-lane ILP 256-bit streaming digest for zero-copy `FePlan` cache lookup.
//!
//! Compiled at `opt-level = 3` in `fullpos-kernels` so the 4-lane mixing loop stays
//! fully unrolled and scheduled without `minsize` suppression.

#[inline]
const fn fe_mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Fast 4-lane ILP 256-bit streaming digest for zero-copy `FePlan` cache lookup.
#[derive(Debug, Clone, Copy)]
pub struct FeDigest256 {
    s0: u64,
    s1: u64,
    s2: u64,
    s3: u64,
}

impl Default for FeDigest256 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl FeDigest256 {
    /// Create a new initialized 256-bit digest state.
    #[inline]
    pub const fn new() -> Self {
        Self {
            s0: 0x243f_6a88_85a3_08d3,
            s1: 0x1319_8a2e_0370_7344,
            s2: 0xa409_3822_299f_31d0,
            s3: 0x082e_fa98_ec4e_6c89,
        }
    }

    /// Mix a single `u64` word into the digest state.
    #[inline]
    pub fn mix_u64(&mut self, v: u64) {
        self.s0 = fe_mix64(self.s0 ^ v.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        self.s1 = self.s1.rotate_left(13).wrapping_add(self.s0);
    }

    /// Mix four 64-bit lanes in parallel.
    #[inline]
    pub fn mix_4(&mut self, a: u64, b: u64, c: u64, d: u64) {
        self.s0 = self
            .s0
            .wrapping_add(a.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .rotate_left(27)
            .wrapping_mul(0xbf58_476d_1ce4_e5b9);
        self.s1 = self
            .s1
            .wrapping_add(b.wrapping_mul(0x94d0_49bb_1331_11eb))
            .rotate_left(31)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.s2 = self
            .s2
            .wrapping_add(c.wrapping_mul(0xd6e8_feb8_6659_fd93))
            .rotate_left(23)
            .wrapping_mul(0x94d0_49bb_1331_11eb);
        self.s3 = self
            .s3
            .wrapping_add(d.wrapping_mul(0xa076_1d64_78bd_642f))
            .rotate_left(29)
            .wrapping_mul(0xd6e8_feb8_6659_fd93);
    }

    /// Mix a slice of `f64` values using 4-lane ILP mixing at `opt-level = 3`.
    #[inline(never)]
    pub fn mix_f64_slice(&mut self, data: &[f64]) {
        self.mix_u64(data.len() as u64);
        let mut chunks = data.chunks_exact(4);
        for ch in &mut chunks {
            self.mix_4(
                ch[0].to_bits(),
                ch[1].to_bits(),
                ch[2].to_bits(),
                ch[3].to_bits(),
            );
        }
        for &v in chunks.remainder() {
            self.mix_u64(v.to_bits());
        }
    }

    /// Mix a slice of `bool` flags packed into 32-element bitmasks at `opt-level = 3`.
    #[inline(never)]
    pub fn mix_bool_slice(&mut self, data: &[bool]) {
        self.mix_u64(data.len() as u64);
        let mut chunks = data.chunks_exact(32);
        for ch in &mut chunks {
            let mut w = [0_u64; 4];
            for (lane, grp) in w.iter_mut().zip(ch.chunks_exact(8)) {
                let mut b = 0_u64;
                for (i, &flag) in grp.iter().enumerate() {
                    if flag {
                        b |= 1_u64 << i;
                    }
                }
                *lane = b;
            }
            self.mix_4(w[0], w[1], w[2], w[3]);
        }
        let mut rem = 0_u64;
        for (i, &flag) in chunks.remainder().iter().enumerate() {
            if flag {
                rem |= 1_u64 << i;
            }
        }
        if !chunks.remainder().is_empty() {
            self.mix_u64(rem);
        }
    }

    /// Finalize the 256-bit digest into four `u64` words.
    #[inline]
    pub fn finish(self) -> [u64; 4] {
        let a = fe_mix64(self.s0 ^ self.s2.rotate_left(17));
        let b = fe_mix64(self.s1 ^ self.s3.rotate_left(29));
        let c = fe_mix64(self.s2 ^ a.rotate_left(41));
        let d = fe_mix64(self.s3 ^ b.rotate_left(11));
        [a, b, c, d]
    }
}

#[cfg(test)]
mod tests {
    use super::FeDigest256;

    #[test]
    fn digest_deterministic_and_sensitive() {
        let vals = [1.0_f64, 2.0, 3.0, 4.0, 5.0];
        let flags = [true, false, true, true, false];
        let mut d1 = FeDigest256::new();
        d1.mix_f64_slice(&vals);
        d1.mix_bool_slice(&flags);
        let mut d2 = FeDigest256::new();
        d2.mix_f64_slice(&vals);
        d2.mix_bool_slice(&flags);
        assert_eq!(d1.finish(), d2.finish());

        let mut d3 = FeDigest256::new();
        d3.mix_f64_slice(&[1.0_f64, 2.0, 3.0, 4.0, 5.5]);
        d3.mix_bool_slice(&flags);
        assert_ne!(d1.finish(), d3.finish());
    }
}
