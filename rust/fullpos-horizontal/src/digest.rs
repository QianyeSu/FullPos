//! Shared 256-bit 4-lane ILP avalanche digest (`Digest256`) for O(1) lock-held plan cache keys.

/// Compact 256-bit avalanche digest replacing multi-MB coordinate/mesh slice copies and
/// lock-held full-array comparisons in bounded LRU plan caches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Digest256([u64; 4]);

impl Digest256 {
    const K0: u64 = 0x9e37_79b9_7f4a_7c15;
    const K1: u64 = 0xbf58_476d_1ce4_e5b9;
    const K2: u64 = 0x94d0_49bb_1331_11eb;
    const K3: u64 = 0x2545_f491_4f6c_dd1d;

    #[inline]
    pub(crate) const fn new(seed: u64) -> Self {
        Self([
            seed ^ 0x243f_6a88_85a3_08d3,
            seed.wrapping_add(0x1319_8a2e_0370_7344),
            seed ^ 0xa409_3822_299f_31d0,
            seed.wrapping_add(0x082e_fa98_ec4e_6c89),
        ])
    }

    #[inline]
    pub(crate) fn mix_u64(&mut self, v: u64) {
        let mut x = v.wrapping_add(Self::K0);
        x = (x ^ (x >> 30)).wrapping_mul(Self::K1);
        x = (x ^ (x >> 27)).wrapping_mul(Self::K2);
        let s = x ^ (x >> 31);

        self.0[0] = (self.0[0] ^ s).rotate_left(13).wrapping_mul(Self::K0);
        self.0[1] = self.0[1]
            .rotate_left(29)
            .wrapping_add(s.wrapping_mul(Self::K1));
        self.0[2] = (self.0[2].wrapping_add(v))
            .rotate_left(19)
            .wrapping_mul(Self::K2)
            ^ self.0[0];
        self.0[3] = (self.0[3] ^ v.rotate_left(37))
            .wrapping_mul(Self::K3)
            .wrapping_add(self.0[1]);
    }

    #[inline]
    pub(crate) fn mix_f64_slice(&mut self, vals: &[f64]) {
        self.mix_u64(vals.len() as u64);
        let [mut s0, mut s1, mut s2, mut s3] = self.0;
        let mut chunks = vals.chunks_exact(4);
        for c in &mut chunks {
            s0 = (s0 ^ c[0].to_bits()).wrapping_mul(Self::K0).rotate_left(27);
            s1 = (s1 ^ c[1].to_bits()).wrapping_mul(Self::K1).rotate_left(31);
            s2 = (s2 ^ c[2].to_bits()).wrapping_mul(Self::K2).rotate_left(29);
            s3 = (s3 ^ c[3].to_bits()).wrapping_mul(Self::K3).rotate_left(23);
        }
        for (i, &v) in chunks.remainder().iter().enumerate() {
            match i {
                0 => s0 = (s0 ^ v.to_bits()).wrapping_mul(Self::K0).rotate_left(27),
                1 => s1 = (s1 ^ v.to_bits()).wrapping_mul(Self::K1).rotate_left(31),
                _ => s2 = (s2 ^ v.to_bits()).wrapping_mul(Self::K2).rotate_left(29),
            }
        }
        self.mix_u64(s0);
        self.mix_u64(s1);
        self.mix_u64(s2);
        self.mix_u64(s3);
    }

    #[inline]
    pub(crate) fn mix_opt_f64_slice(&mut self, vals: Option<&[f64]>) {
        match vals {
            Some(slice) => {
                self.mix_u64(1);
                self.mix_f64_slice(slice);
            }
            None => self.mix_u64(0),
        }
    }

    /// 4-lane ILP pair-slice digest for `(lats, lons)` (~6-10x faster than serial per-float mix
    /// while preserving exact 256-bit single-bit & swap sensitivity).
    #[inline]
    pub(crate) fn mix_f64_pair_slice(&mut self, a: &[f64], b: &[f64]) {
        if a.len() != b.len() {
            self.mix_f64_slice(a);
            self.mix_f64_slice(b);
            return;
        }
        self.mix_u64(a.len() as u64);
        let [mut s0, mut s1, mut s2, mut s3] = self.0;
        let n = a.len();
        let pairs2 = n & !1;
        let mut i = 0_usize;
        while i < pairs2 {
            s0 = (s0 ^ a[i].to_bits()).wrapping_mul(Self::K0).rotate_left(27);
            s1 = (s1 ^ b[i].to_bits()).wrapping_mul(Self::K1).rotate_left(31);
            s2 = (s2 ^ a[i + 1].to_bits())
                .wrapping_mul(Self::K2)
                .rotate_left(29);
            s3 = (s3 ^ b[i + 1].to_bits())
                .wrapping_mul(Self::K3)
                .rotate_left(23);
            i += 2;
        }
        if pairs2 < n {
            s0 = (s0 ^ a[pairs2].to_bits())
                .wrapping_mul(Self::K0)
                .rotate_left(27);
            s1 = (s1 ^ b[pairs2].to_bits())
                .wrapping_mul(Self::K1)
                .rotate_left(31);
        }
        self.mix_u64(s0);
        self.mix_u64(s1);
        self.mix_u64(s2);
        self.mix_u64(s3);
    }

    #[inline]
    pub(crate) fn mix_usize_slice(&mut self, vals: &[usize]) {
        self.mix_u64(vals.len() as u64);
        let [mut s0, mut s1, mut s2, mut s3] = self.0;
        let mut chunks = vals.chunks_exact(4);
        for c in &mut chunks {
            s0 = (s0 ^ (c[0] as u64)).wrapping_mul(Self::K0).rotate_left(27);
            s1 = (s1 ^ (c[1] as u64)).wrapping_mul(Self::K1).rotate_left(31);
            s2 = (s2 ^ (c[2] as u64)).wrapping_mul(Self::K2).rotate_left(29);
            s3 = (s3 ^ (c[3] as u64)).wrapping_mul(Self::K3).rotate_left(23);
        }
        for (i, &v) in chunks.remainder().iter().enumerate() {
            match i {
                0 => s0 = (s0 ^ (v as u64)).wrapping_mul(Self::K0).rotate_left(27),
                1 => s1 = (s1 ^ (v as u64)).wrapping_mul(Self::K1).rotate_left(31),
                _ => s2 = (s2 ^ (v as u64)).wrapping_mul(Self::K2).rotate_left(29),
            }
        }
        self.mix_u64(s0);
        self.mix_u64(s1);
        self.mix_u64(s2);
        self.mix_u64(s3);
    }

    #[inline]
    pub(crate) fn mix_u32_slice(&mut self, vals: &[u32]) {
        self.mix_u64(vals.len() as u64);
        let [mut s0, mut s1, mut s2, mut s3] = self.0;
        let mut chunks = vals.chunks_exact(4);
        for c in &mut chunks {
            s0 = (s0 ^ u64::from(c[0]))
                .wrapping_mul(Self::K0)
                .rotate_left(27);
            s1 = (s1 ^ u64::from(c[1]))
                .wrapping_mul(Self::K1)
                .rotate_left(31);
            s2 = (s2 ^ u64::from(c[2]))
                .wrapping_mul(Self::K2)
                .rotate_left(29);
            s3 = (s3 ^ u64::from(c[3]))
                .wrapping_mul(Self::K3)
                .rotate_left(23);
        }
        for (i, &v) in chunks.remainder().iter().enumerate() {
            match i {
                0 => s0 = (s0 ^ u64::from(v)).wrapping_mul(Self::K0).rotate_left(27),
                1 => s1 = (s1 ^ u64::from(v)).wrapping_mul(Self::K1).rotate_left(31),
                _ => s2 = (s2 ^ u64::from(v)).wrapping_mul(Self::K2).rotate_left(29),
            }
        }
        self.mix_u64(s0);
        self.mix_u64(s1);
        self.mix_u64(s2);
        self.mix_u64(s3);
    }

    #[inline]
    pub(crate) fn mix_u32_triples(&mut self, vals: &[[u32; 3]]) {
        self.mix_u64(vals.len() as u64);
        let [mut s0, mut s1, mut s2, mut s3] = self.0;
        for tri in vals {
            s0 = (s0 ^ u64::from(tri[0]))
                .wrapping_mul(Self::K0)
                .rotate_left(27);
            s1 = (s1 ^ u64::from(tri[1]))
                .wrapping_mul(Self::K1)
                .rotate_left(31);
            s2 = (s2 ^ u64::from(tri[2]))
                .wrapping_mul(Self::K2)
                .rotate_left(29);
            s3 = s3.wrapping_add(s0 ^ s1.rotate_left(11) ^ s2.rotate_left(23));
        }
        self.mix_u64(s0);
        self.mix_u64(s1);
        self.mix_u64(s2);
        self.mix_u64(s3);
    }

    #[inline]
    pub(crate) fn mix_u32_quads(&mut self, vals: &[[u32; 4]]) {
        self.mix_u64(vals.len() as u64);
        let [mut s0, mut s1, mut s2, mut s3] = self.0;
        for quad in vals {
            s0 = (s0 ^ u64::from(quad[0]))
                .wrapping_mul(Self::K0)
                .rotate_left(27);
            s1 = (s1 ^ u64::from(quad[1]))
                .wrapping_mul(Self::K1)
                .rotate_left(31);
            s2 = (s2 ^ u64::from(quad[2]))
                .wrapping_mul(Self::K2)
                .rotate_left(29);
            s3 = (s3 ^ u64::from(quad[3]))
                .wrapping_mul(Self::K3)
                .rotate_left(23);
        }
        self.mix_u64(s0);
        self.mix_u64(s1);
        self.mix_u64(s2);
        self.mix_u64(s3);
    }

    #[inline]
    pub(crate) fn mix_bools(&mut self, vals: &[bool]) {
        self.mix_u64(vals.len() as u64);
        let mut word = 0_u64;
        for (i, &b) in vals.iter().enumerate() {
            if b {
                word |= 1_u64 << (i & 63);
            }
            if (i & 63) == 63 {
                self.mix_u64(word);
                word = 0;
            }
        }
        if (vals.len() & 63) != 0 {
            self.mix_u64(word);
        }
    }
}

#[inline]
fn fe_mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Fast 4-lane ILP 256-bit streaming digest for zero-copy [`crate::FePlan`] cache lookup.
///
/// Compiled inside `fullpos-horizontal` at `opt-level = 3` so size-optimized FFI bindings
/// can hash coordinate and connectivity buffers without `minsize` loop penalties.
#[derive(Debug, Clone, Copy)]
pub struct FeDigest256 {
    s0: u64,
    s1: u64,
    s2: u64,
    s3: u64,
}

impl Default for FeDigest256 {
    fn default() -> Self {
        Self::new()
    }
}

impl FeDigest256 {
    /// Construct a new digest initialized with fixed 256-bit avalanche seeds.
    #[inline]
    pub const fn new() -> Self {
        Self {
            s0: 0x243f_6a88_85a3_08d3,
            s1: 0x1319_8a2e_0370_7344,
            s2: 0xa409_3822_299f_31d0,
            s3: 0x082e_fa98_ec4e_6c89,
        }
    }

    /// Mix a single 64-bit value into the digest state.
    #[inline]
    pub fn mix_u64(&mut self, v: u64) {
        self.s0 = fe_mix64(self.s0 ^ v.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        self.s1 = self.s1.rotate_left(13).wrapping_add(self.s0);
    }

    /// Mix four 64-bit lanes in parallel into the digest state.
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

    /// Mix a slice of `f64` values bit-identically using 4-lane ILP.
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

    /// Mix a slice of `bool` mask flags using 32-flag bit-packed 4-lane ILP.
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

    /// Mix a slice of `u32` connectivity indices using 4-lane ILP.
    #[inline(never)]
    pub fn mix_u32_slice(&mut self, data: &[u32]) {
        self.mix_u64(data.len() as u64);
        let mut chunks = data.chunks_exact(4);
        for ch in &mut chunks {
            self.mix_4(
                u64::from(ch[0]),
                u64::from(ch[1]),
                u64::from(ch[2]),
                u64::from(ch[3]),
            );
        }
        for &v in chunks.remainder() {
            self.mix_u64(u64::from(v));
        }
    }

    /// Mix a slice of `i32` connectivity indices (sign-extended to `u64`) using 4-lane ILP.
    #[inline(never)]
    pub fn mix_i32_slice(&mut self, data: &[i32]) {
        self.mix_u64(data.len() as u64);
        let mut chunks = data.chunks_exact(4);
        for ch in &mut chunks {
            self.mix_4(
                (i64::from(ch[0])) as u64,
                (i64::from(ch[1])) as u64,
                (i64::from(ch[2])) as u64,
                (i64::from(ch[3])) as u64,
            );
        }
        for &v in chunks.remainder() {
            self.mix_u64((i64::from(v)) as u64);
        }
    }

    /// Mix a slice of `i64` connectivity indices using 4-lane ILP.
    #[inline(never)]
    pub fn mix_i64_slice(&mut self, data: &[i64]) {
        self.mix_u64(data.len() as u64);
        let mut chunks = data.chunks_exact(4);
        for ch in &mut chunks {
            self.mix_4(ch[0] as u64, ch[1] as u64, ch[2] as u64, ch[3] as u64);
        }
        for &v in chunks.remainder() {
            self.mix_u64(v as u64);
        }
    }

    /// Finalize the 256-bit avalanche digest.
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
    use super::Digest256;

    #[test]
    fn digest256_single_bit_swap_and_optional_sensitivity() {
        let a = [0.1_f64, 0.2, 0.3, 0.4, 0.5];
        let b = [1.1_f64, 1.2, 1.3, 1.4, 1.5];

        // f64 slice single-bit flip & element swap
        let mut d0 = Digest256::new(0x1234);
        d0.mix_f64_slice(&a);
        let mut a_flip = a;
        a_flip[3] = f64::from_bits(a_flip[3].to_bits() ^ 1);
        let mut d1 = Digest256::new(0x1234);
        d1.mix_f64_slice(&a_flip);
        assert_ne!(d0, d1);

        let mut a_swap = a;
        a_swap.swap(0, 4);
        let mut d2 = Digest256::new(0x1234);
        d2.mix_f64_slice(&a_swap);
        assert_ne!(d0, d2);

        // f64 pair slice single-bit flip & pair swap
        let mut p0 = Digest256::new(0x5678);
        p0.mix_f64_pair_slice(&a, &b);
        let mut b_flip = b;
        b_flip[4] = f64::from_bits(b_flip[4].to_bits() ^ 1);
        let mut p1 = Digest256::new(0x5678);
        p1.mix_f64_pair_slice(&a, &b_flip);
        assert_ne!(p0, p1);

        let mut a_pswap = a;
        let mut b_pswap = b;
        a_pswap.swap(1, 2);
        b_pswap.swap(1, 2);
        let mut p2 = Digest256::new(0x5678);
        p2.mix_f64_pair_slice(&a_pswap, &b_pswap);
        assert_ne!(p0, p2);

        // Optional f64 slice presence tag distinguishes None vs Some(&[]) and swapped Some/None
        let mut o_none = Digest256::new(0x9abc);
        o_none.mix_opt_f64_slice(None);
        o_none.mix_opt_f64_slice(Some(&a));
        let mut o_some = Digest256::new(0x9abc);
        o_some.mix_opt_f64_slice(Some(&a));
        o_some.mix_opt_f64_slice(None);
        assert_ne!(o_none, o_some);

        let mut o_empty = Digest256::new(0x9abc);
        o_empty.mix_opt_f64_slice(Some(&[]));
        let mut o_only_none = Digest256::new(0x9abc);
        o_only_none.mix_opt_f64_slice(None);
        assert_ne!(o_empty, o_only_none);

        // u32 triples & quads vertex mutation and swap sensitivity
        let tris = [[0_u32, 1, 2], [2, 3, 0]];
        let tris_mut = [[0_u32, 1, 2], [2, 4, 0]];
        let tris_swap = [[1_u32, 0, 2], [2, 3, 0]];
        let mut t0 = Digest256::new(0xdef0);
        t0.mix_u32_triples(&tris);
        let mut t1 = Digest256::new(0xdef0);
        t1.mix_u32_triples(&tris_mut);
        let mut t2 = Digest256::new(0xdef0);
        t2.mix_u32_triples(&tris_swap);
        assert_ne!(t0, t1);
        assert_ne!(t0, t2);

        let quads = [[0_u32, 1, 2, 3], [3, 2, 4, 5]];
        let quads_mut = [[0_u32, 1, 2, 3], [3, 2, 4, 6]];
        let mut q0 = Digest256::new(0xdef1);
        q0.mix_u32_quads(&quads);
        let mut q1 = Digest256::new(0xdef1);
        q1.mix_u32_quads(&quads_mut);
        assert_ne!(q0, q1);
    }
}
