// SPDX-License-Identifier: Apache-2.0
// Copyright 1996, 2003, 2007, 2013 Nikolaus Hansen.
// Reference shuffled Park–Miller stream and polar Gaussian sampling.

pub(super) struct Random {
    state: i64,
    shuffle: [i64; 32],
    value: i64,
    spare: Option<f64>,
}

impl Random {
    pub(super) fn new(mut seed: u32) -> Self {
        if seed == 0 {
            seed = rand::random::<u32>().max(1);
        }
        while seed > 2_000_000_000 {
            seed /= 2;
        }
        let mut stream = Self {
            state: i64::from(seed),
            shuffle: [0; 32],
            value: 0,
            spare: None,
        };
        for i in (0..40).rev() {
            stream.advance();
            if i < 32 {
                stream.shuffle[i] = stream.state;
            }
        }
        stream.value = stream.shuffle[0];
        stream
    }

    fn advance(&mut self) {
        self.state = (16_807 * self.state) % 2_147_483_647;
    }

    fn uniform(&mut self) -> f64 {
        self.advance();
        let slot = (self.value / 67_108_865) as usize;
        self.value = std::mem::replace(&mut self.shuffle[slot], self.state);
        self.value as f64 / 2_147_483_647.0
    }

    pub(super) fn normal(&mut self) -> f64 {
        if let Some(value) = self.spare.take() {
            return value;
        }
        loop {
            let x = 2.0 * self.uniform() - 1.0;
            let y = 2.0 * self.uniform() - 1.0;
            let r2 = x * x + y * y;
            if r2 > 0.0 && r2 < 1.0 {
                let scale = (-2.0 * r2.ln() / r2).sqrt();
                self.spare = Some(scale * x);
                return scale * y;
            }
        }
    }
}
