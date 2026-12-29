// Little-endian AArch64 only. All loads have 16 accessible bytes, including
// at EOF. The ordinary scalar paths handle tails and exceptional cases.
use std::arch::aarch64::*;

#[inline]
pub fn load(bytes: &[u8; 16]) -> uint8x16_t {
    // SAFETY: NEON is enabled at compile time. Unaligned load, 16 valid bytes.
    unsafe { vld1q_u8(bytes.as_ptr()) }
}

#[inline]
fn mask(v: uint8x16_t) -> u64 {
    // SAFETY: NEON is enabled at compile time.
    unsafe {
        let bits = vshrn_n_u16::<4>(vreinterpretq_u16_u8(v));
        vget_lane_u64::<0>(vreinterpret_u64_u8(bits))
    }
}

#[inline]
fn crlf(v: uint8x16_t) -> uint8x16_t {
    // SAFETY: NEON is enabled at compile time.
    unsafe { vorrq_u8(vceqq_u8(v, vdupq_n_u8(b'\n')), vceqq_u8(v, vdupq_n_u8(b'\r'))) }
}

/// Exact high bit in every nibble. Lower bits do not participate.
#[inline]
pub fn special(bytes: &[u8; 16]) -> u64 {
    let v = load(bytes);
    // SAFETY: NEON is enabled at compile time.
    unsafe {
        // Narrowing keeps different halves of even and odd bytes.
        // Replicate the high bit across every lane before packing.
        let high = vcgeq_u8(v, vdupq_n_u8(0x80));
        mask(vorrq_u8(crlf(v), high)) & 0x8888_8888_8888_8888
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn special_high_bit_every_byte_and_lane() {
        for i in 0..16 {
            for b in u8::MIN..=u8::MAX {
                let mut chunk = [b'x'; 16];
                chunk[i] = b;
                let hit = b >= 0x80 || matches!(b, b'\r' | b'\n');
                assert_eq!(special(&chunk), u64::from(hit) << (4 * i + 3));
            }
        }
    }
}
