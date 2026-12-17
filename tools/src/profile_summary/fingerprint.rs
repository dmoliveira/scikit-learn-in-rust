//! Match the study runner's NumPy fingerprints: dtype and tuple shape
//! precede each contiguous array. Headers do not count as buffer space.
use sha2::{Digest, Sha256};

pub(super) fn hex(hash: Sha256) -> String {
    hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

// Groups are rows for CSR, columns for CSC. Return the running hash so
// studies with sample weights can append them after the matrix buffers.
pub(super) fn compressed(
    groups: impl IntoIterator<Item = impl IntoIterator<Item = (usize, f64)>>,
    boolean: bool,
) -> (usize, Sha256) {
    let mut hash = Sha256::new();
    let bytes = append_compressed(&mut hash, groups, boolean);
    (bytes, hash)
}

// A supervised workload may hash training CSR, labels, then query CSR.
pub(super) fn append_compressed(
    hash: &mut Sha256,
    groups: impl IntoIterator<Item = impl IntoIterator<Item = (usize, f64)>>,
    boolean: bool,
) -> usize {
    let mut offsets = Vec::from(0_i32.to_le_bytes());
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for group in groups {
        for (index, value) in group {
            indices.extend((index as i32).to_le_bytes());
            if boolean {
                values.push(u8::from(value != 0.));
            } else {
                values.extend(value.to_le_bytes());
            }
        }
        offsets.extend(((indices.len() / 4) as i32).to_le_bytes());
    }
    for (dtype, n, bytes) in [
        ("<i4", offsets.len() / 4, &offsets),
        ("<i4", indices.len() / 4, &indices),
        (
            if boolean { "|b1" } else { "<f8" },
            indices.len() / 4,
            &values,
        ),
    ] {
        hash.update(format!("{dtype}:({n},):"));
        hash.update(bytes);
    }
    offsets.len() + indices.len() + values.len()
}
