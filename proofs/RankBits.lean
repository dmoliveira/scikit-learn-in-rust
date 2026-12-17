import RollingOrder

namespace RankBits

open RollingOrder

abbrev Bits := BitVec 64
abbrev minusZero := 0x8000000000000000#64

-- IEEE binary64 interchange bits. Exponent 2047 is infinity or NaN
-- regardless of sign or payload. Neither sign of zero is strictly negative.
def magnitude (x : Bits) := x &&& 0x7fffffffffffffff#64
def exponent (x : Bits) := (x >>> 52) &&& 0x7ff#64
def finite (x : Bits) := decide (magnitude x < 0x7ff0000000000000#64)
def admit (x : Bits) := finite x && (!x.msb || magnitude x == 0)

theorem magnitude_nat (x : Bits) : (magnitude x).toNat = x.toNat % 2^63 := by
  rw [magnitude, BitVec.toNat_and]
  exact Nat.and_two_pow_sub_one_eq_mod x.toNat 63

theorem exponent_nat (x : Bits) : (exponent x).toNat = x.toNat / 2^52 % 2^11 := by
  rw [exponent, BitVec.toNat_and, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
  exact Nat.and_two_pow_sub_one_eq_mod _ 11

theorem finite_iff (x : Bits) : finite x = true ↔ exponent x ≠ 0x7ff#64 := by
  rw [finite, decide_eq_true_eq, BitVec.lt_def, magnitude_nat, Ne, ← BitVec.toNat_inj,
    exponent_nat]
  change x.toNat % 2^63 < 0x7ff0000000000000 ↔ x.toNat / 2^52 % 2^11 ≠ 2047
  omega

theorem admission (x : Bits) :
    admit x = true ↔ exponent x ≠ 0x7ff#64 ∧ (x.msb = false ∨ magnitude x = 0) := by
  simp [admit, finite_iff]

-- Interpret a finite word in exact multiples of 2^(-1074). Normals
-- include the hidden leading one; subnormals do not. No Float primitive
-- or rounding assumption is needed to test strict negativity.
def units (x : Bits) : Nat :=
  let fraction := x.toNat % 2^52
  let e := (exponent x).toNat
  if e = 0 then fraction else (2^52 + fraction) * 2^(e-1)

def signedUnits (x : Bits) : Int := if x.msb then -(units x : Int) else units x

theorem zero_units (x : Bits) : units x = 0 ↔ magnitude x = 0 := by
  rw [← BitVec.toNat_inj, magnitude_nat]
  change units x = 0 ↔ x.toNat % 2^63 = 0
  unfold units
  dsimp only
  rw [exponent_nat]
  split
  · omega
  · have pos : 0 < 2^(x.toNat / 2^52 % 2^11 - 1) := Nat.pow_pos (by decide)
    rw [Nat.mul_eq_zero]
    omega

theorem finite_nonnegative (x : Bits) :
    admit x = true ↔ exponent x ≠ 0x7ff#64 ∧ 0 ≤ signedUnits x := by
  rw [admission, ← zero_units, signedUnits]
  cases x.msb <;> simp

-- The entire admissible set is a contiguous unsigned interval plus
-- a single exceptional point. In particular -min_subnormal is excluded.
theorem bit_range (x : Bits) :
    admit x = true ↔ x.toNat < 0x7ff0000000000000 ∨ x = minusZero := by
  have bound := x.isLt
  simp only [admit, finite, Bool.and_eq_true, decide_eq_true_eq, BitVec.lt_def, magnitude_nat,
    Bool.or_eq_true, Bool.not_eq_true', BitVec.msb_eq_false_iff_two_mul_lt, beq_iff_eq,
    ← BitVec.toNat_inj]
  change x.toNat % 2^63 < 0x7ff0000000000000 ∧ (2*x.toNat < 2^64 ∨ x.toNat % 2^63 = 0)
    ↔ x.toNat < 0x7ff0000000000000 ∨ x.toNat = 2^63
  omega

-- Rust f64::total_cmp treats the word as signed, copies the sign across
-- the word, shifts that mask logically by one, XORs, then compares i64s.
def signed (x : Bits) := x ^^^ ((x.sshiftRight 63) >>> 1)
def before (x y : Bits) := (signed x).sle (signed y)

-- Shift the signed result by one to get the Nat keys used in both
-- indexes. The native code stores the original bits, not these keys.
def encode (x : Bits) := if x = minusZero then 0 else x.toNat + 1
def decode (k : Nat) := if k = 0 then minusZero else BitVec.ofNat 64 (k-1)

variable {x y : Bits} {xs : List Bits}

theorem unchanged (positive : x.msb = false) : signed x = x := by
  have small := BitVec.msb_eq_false_iff_two_mul_lt.mp positive
  have zero : x >>> 63 = 0#64 := by
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, BitVec.toNat_zero]
    omega
  rw [signed, BitVec.sshiftRight_eq_of_msb_false positive, zero]
  exact BitVec.xor_zero

theorem signed_key (ok : admit x = true) :
    (signed x).toInt = (encode x : Int) - 1 := by
  rcases (bit_range x).mp ok with small | rfl
  · have sign : x.msb = false := BitVec.msb_eq_false_iff_two_mul_lt.mpr (by omega)
    have ne : x ≠ minusZero := by
      intro h
      rw [h] at sign
      contradiction
    rw [unchanged sign, BitVec.toInt_eq_toNat_of_msb sign, encode, ite_eq_right ne]
    omega
  · decide

theorem compare_le (a : admit x = true) (b : admit y = true) :
    before x y = decide (encode x ≤ encode y) := by
  apply Bool.eq_iff_iff.mpr
  rw [before, BitVec.sle_iff_toInt_le, signed_key a, signed_key b, decide_eq_true_eq]
  omega

theorem compare_lt (a : admit x = true) (b : admit y = true) :
    (signed x).slt (signed y) = true ↔ encode x < encode y := by
  rw [BitVec.slt_iff_toInt_lt, signed_key a, signed_key b]
  omega

theorem roundtrip (x : Bits) : decode (encode x) = x := by
  by_cases zero : x = minusZero
  · subst x; rfl
  simp [encode, zero, decode]

theorem tie_iff (a : admit x = true) (b : admit y = true) :
    (signed x).toInt = (signed y).toInt ↔ x = y := by
  constructor
  · rw [signed_key a, signed_key b]
    intro same
    rw [← roundtrip x, ← roundtrip y, show encode x = encode y by omega]
  · rintro rfl; rfl

theorem first_three :
    admit minusZero = true ∧ admit 0 = true ∧ admit 1 = true ∧
    encode minusZero = 0 ∧ encode 0 = 1 ∧ encode 1 = 2 ∧
    (signed minusZero).slt (signed 0) = true ∧ (signed 0).slt (signed 1) = true := by
  decide

def Clean (xs : List Bits) := ∀ x ∈ xs, admit x = true
def suffix (w : Nat) (xs : List Bits) := xs.drop (xs.length - w)
def ranked (xs : List Bits) := xs.mergeSort before
def reading (w rank : Nat) (xs : List Bits) :=
  if w ≤ xs.length then (ranked (suffix w xs))[rank-1]? else none

theorem recover (xs : List Bits) : (xs.map encode).map decode = xs := by
  simp [List.map_map, Function.comp_def, roundtrip]

theorem same_bits {ys : List Bits} : xs.map encode = ys.map encode ↔ xs = ys := by
  constructor
  · intro h
    rw [← recover xs, ← recover ys, h]
  · rintro rfl; rfl

theorem map_suffix (w : Nat) (xs : List Bits) :
    (suffix w xs).map encode = recent w (xs.map encode) := by
  simp [suffix, recent, List.map_drop]

theorem sort_keys (ok : Clean xs) : (ranked xs).map encode = sorted (xs.map encode) :=
  List.map_mergeSort (fun a ha b hb => compare_le (ok a ha) (ok b hb))

theorem decode_rank (ok : Clean xs) (w rank : Nat) :
    (if w ≤ (xs.map encode).length then (sorted (recent w (xs.map encode)))[rank-1]?
      else none).map decode = reading w rank xs := by
  have tail : Clean (suffix w xs) := fun x hx => ok x (List.mem_of_mem_drop hx)
  rw [← map_suffix, ← sort_keys tail, List.length_map, reading]
  split
  · rw [← List.getElem?_map, recover]
  · rfl

end RankBits
