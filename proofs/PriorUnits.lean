import RankBits
import SegmentRound
import TargetCounts

namespace PriorUnits

-- Positive smoothing s = t / 2^1074, below twice the smallest normal.
-- An absent class in a nonempty, known category has no local numerator.
-- h of the N training rows have that class; n rows have the category.
def scale : Nat := 2^1074
set_option exponentiation.threshold 1074 in
private theorem large : 2^171 ≤ scale :=
  Nat.pow_le_pow_right (by decide) (by decide : 171 ≤ 1074)

def rounded (a b : Nat) := (a + (b-1)/2) / b
def save (t h n N : Nat) := rounded (t*h) (n*N)
def value (t h n N : Nat) : Rat :=
  ((t*h*scale : Nat) : Rat) / ((n*N*scale + N*t : Nat) : Rat)

variable {t h n N a b : Nat}

theorem direct_bits {w : RankBits.Bits} (small : w.toNat < 2^53) :
    RankBits.units w = w.toNat := by
  simp only [RankBits.units, RankBits.exponent_nat]
  split
  · omega
  · have eq : w.toNat / 2^52 % 2^11 = 1 := by omega
    rw [eq, Nat.sub_self, Nat.pow_zero, Nat.mul_one]
    omega

theorem width (small : t < 2^53) (hits : h ≤ N) (size : n ≤ N) (fits : N < 2^64) :
    t*h < 2^117 ∧ n*N < 2^128 ∧ t*h + (n*N-1)/2 < 2^128 := by
  have num := Nat.mul_lt_mul_of_lt_of_lt small (Nat.lt_of_le_of_lt hits fits)
  have den := Nat.mul_lt_mul_of_lt_of_lt (Nat.lt_of_le_of_lt size fits) fits
  omega

theorem down (a : Nat) (pos : 0 < b) :
    2 * rounded a b * b < 2*a+b ∧ 2*a ≤ (2 * rounded a b + 1) * b := by
  have lo : rounded a b * b ≤ a + (b-1)/2 := Nat.div_mul_le_self ..
  have hi := (Nat.div_le_iff_le_mul pos).mp (Nat.le_refl (rounded a b))
  rw [Nat.add_mul, Nat.one_mul, Nat.mul_assoc]
  omega

theorem result_bound (t : Nat) (hn : 0 < n) (total : 0 < N) (hits : h ≤ N) :
    save t h n N ≤ t := by
  have le := Nat.mul_le_mul_left t (Nat.le_trans hits (Nat.le_mul_of_pos_left N hn))
  have pos := Nat.mul_pos hn total
  rw [save, rounded, Nat.div_le_iff_le_mul pos]
  omega

theorem saved_bits (small : t < 2^53) (hn : 0 < n) (total : 0 < N) (hits : h ≤ N) :
    RankBits.units (BitVec.ofNat 64 (save t h n N)) = save t h n N := by
  have bound := Nat.lt_of_le_of_lt (result_bound t hn total hits) small
  rw [direct_bits, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
  exact bound

theorem nonzero (t h : Nat) (hn : 0 < n) (total : 0 < N) :
    0 < save t h n N ↔ n*N < 2*(t*h) := by
  rw [save, rounded, Nat.lt_div_iff_mul_lt (Nat.mul_pos hn total), Nat.zero_mul]
  omega

-- The correction is too small to cross a strict midpoint. When the
-- uncorrected quotient ties, adding it to the denominator *does* matter.
theorem strict (a : Nat) (pos : 0 < b) {s e : Nat} (extra : 0 < e)
    (room : 2 * rounded a b * e < s) :
    let q := rounded a b
    let d := b*s+e
    2*q*d < 2*(a*s)+d ∧ 2*(a*s) < (2*q+1)*d := by
  obtain ⟨lo, hi⟩ := down a pos
  have low := Nat.mul_le_mul_right s lo
  have high := Nat.mul_le_mul_right s hi
  have positive := Nat.mul_pos (show 0 < 2*rounded a b+1 by omega) extra
  dsimp only
  rw [Nat.mul_add, Nat.mul_add (2*rounded a b+1), ← Nat.mul_assoc, ← Nat.mul_assoc,
    ← Nat.mul_assoc]
  rw [Nat.succ_mul, Nat.add_mul (2*a)] at low
  omega

theorem interval (tiny : 0 < t) (small : t < 2^53) (hn : 0 < n) (total : 0 < N)
    (hits : h ≤ N) (fits : N < 2^64) :
    let q : Rat := save t h n N
    2*q < 2*value t h n N+1 ∧ 2*value t h n N < 2*q+1 := by
  have bound := Nat.lt_of_le_of_lt (result_bound t hn total hits) small
  have room := Nat.mul_lt_mul_of_lt_of_lt (show 2*save t h n N < 2^54 by omega)
    (Nat.mul_lt_mul_of_lt_of_lt fits small)
  have extra := Nat.mul_pos total tiny
  have margin : 2 * save t h n N * (N*t) < scale :=
    Nat.lt_of_lt_of_le room (Nat.le_trans (by decide : 2^54 * (2^64*2^53) ≤ 2^171) large)
  obtain ⟨lo, hi⟩ := strict (t*h) (Nat.mul_pos hn total) extra margin
  let d := n*N*scale+N*t
  let q := save t h n N
  have pos : 0 < (d : Rat) := Rat.natCast_pos.mpr (by unfold d; omega)
  have eq : value t h n N * d = ((t*h*scale : Nat) : Rat) := Rat.div_mul_cancel (Rat.ne_of_gt pos)
  change 2*q*d < 2*(t*h*scale)+d at lo
  change 2*(t*h*scale) < (2*q+1)*d at hi
  rw [← Rat.natCast_lt_natCast] at lo hi
  simp only [Rat.natCast_add, Rat.natCast_mul, Rat.natCast_ofNat] at lo hi eq
  change 2*(q : Rat) < 2*value t h n N+1 ∧ 2*value t h n N < 2*(q : Rat)+1
  rw [← Rat.mul_lt_mul_right pos, ← Rat.mul_lt_mul_right (a := 2*value t h n N) pos]
  grind

theorem nearest (tiny : 0 < t) (small : t < 2^53) (hn : 0 < n) (total : 0 < N)
    (hits : h ≤ N) (fits : N < 2^64) (z : Nat) (ne : z ≠ save t h n N) :
    SegmentRound.error (value t h n N) (save t h n N) <
      SegmentRound.error (value t h n N) z := by
  have := interval tiny small hn total hits fits
  by_cases below : z < save t h n N
  · have gap := Rat.natCast_le_natCast.mpr (show z+1 ≤ save t h n N by omega)
    rw [Rat.natCast_add, Rat.natCast_ofNat] at gap
    exact (SegmentRound.distances (Rat.natCast_lt_natCast.mpr below) _).2.1.mpr (by grind)
  · have gap := Rat.natCast_le_natCast.mpr (show save t h n N+1 ≤ z by omega)
    rw [Rat.natCast_add, Rat.natCast_ofNat] at gap
    exact (SegmentRound.distances (Rat.natCast_lt_natCast.mpr (by omega : save t h n N < z))
      _).1.mpr (by grind)

-- Connect the scaled rational to the counted estimator, including the
-- prior frequency before division, rather than a rounded stored mean.
theorem encoded (t h : Nat) (hn : 0 < n) (total : 0 < N) :
    TargetCounts.resolve (some (t / (scale : Rat))) true ⟨n,0⟩ ⟨N,h⟩ * scale =
      value t h n N := by
  have ns := Rat.natCast_pos.mpr hn
  have nt := Rat.natCast_pos.mpr total
  have sc := Rat.natCast_pos.mpr (Nat.lt_of_lt_of_le (by decide) large)
  let s : Rat := t / (scale : Rat)
  have sn : 0 ≤ s := Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.mpr sc))
  have se : s * scale = t := Rat.div_mul_cancel (Rat.ne_of_gt sc)
  have den : 0 < (n : Rat) + s := by grind
  have pos := Rat.mul_pos (Rat.mul_pos den nt) sc
  have eq : ((n*N*scale+N*t : Nat) : Rat) = (n + s) * N * scale := by
    simp only [Rat.natCast_add, Rat.natCast_mul]
    grind
  have a := Rat.div_mul_cancel (a := (h : Rat)) (Rat.ne_of_gt nt)
  have b := Rat.div_mul_cancel (a := (h / (N : Rat)) * s) (Rat.ne_of_gt den)
  have r := Rat.div_mul_cancel (a := ((t*h*scale : Nat) : Rat)) (Rat.ne_of_gt pos)
  rw [TargetCounts.resolve, ite_eq_left (by simp [Nat.ne_of_gt hn]), value, eq]
  change (0 / (n : Rat) * n + h / (N : Rat) * s) / (n + s) * scale = _
  have zero : 0 / (n : Rat) = 0 := by simp [Rat.div_def]
  rw [zero, Rat.zero_mul, Rat.zero_add]
  suffices same : (h / (N : Rat) * s) / (n+s) * scale * ((n+s)*N*scale) =
      ((t*h*scale : Nat) : Rat) by
    exact Rat.le_antisymm (Rat.le_of_mul_le_mul_right (by rw [same, r]; grind) pos)
      (Rat.le_of_mul_le_mul_right (by rw [same, r]; grind) pos)
  rw [Rat.natCast_mul, Rat.natCast_mul]
  grind

end PriorUnits
