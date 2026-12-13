/// The 48-bit LCG and bounded draw used by java.util.Random.
pub(super) struct JavaRandom(u64);

impl JavaRandom {
    const MULTIPLIER: u64 = 0x5deece66d;
    const MASK: u64 = (1 << 48) - 1;

    pub(super) fn new(seed: u64) -> Self {
        Self((seed ^ Self::MULTIPLIER) & Self::MASK)
    }

    fn next31(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(Self::MULTIPLIER).wrapping_add(11) & Self::MASK;
        (self.0 >> 17) as u32
    }

    pub(super) fn next_int(&mut self, bound: usize) -> usize {
        assert!((1..=i32::MAX as usize).contains(&bound));
        let bound = bound as u32;
        if bound.is_power_of_two() {
            return ((u64::from(bound) * u64::from(self.next31())) >> 31) as usize;
        }
        loop {
            let bits = self.next31();
            let value = bits % bound;
            if bits + (bound - 1) - value <= i32::MAX as u32 {
                return value as usize;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::JavaRandom;

    #[test]
    fn matches_java_random_seed_zero() {
        let mut rng = JavaRandom::new(0);
        let draws = (0..5).map(|_| rng.next_int(100)).collect::<Vec<_>>();
        assert_eq!(draws, [60, 48, 29, 47, 15]);
    }
}
