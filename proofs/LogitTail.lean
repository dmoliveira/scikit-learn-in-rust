import Normalization

namespace LogitTail
open Normalization

-- One multinomial query. x contains the already shifted exponentials,
-- not the logits. No assumptions about the accuracy of exp or log.
variable {k w y j : Nat} {x : Row}

def others (k j : Nat) (x : Row) :=
  (((List.range k).filter fun i => i != j).map x).sum

-- The kernel omits exactly one position, not every entry equal to it.
theorem split_mass (x : Row) (inside : j < k) :
    mass k x = x j + others k j x := by
  suffices ∀ ids : List Nat, ids.Nodup → j ∈ ids →
      (ids.map x).sum = x j + ((ids.filter fun i => i != j).map x).sum from
    this _ List.nodup_range (List.mem_range.mpr inside)
  intro ids
  induction ids with
  | nil => simp
  | cons i ids ih =>
    intro unique member
    obtain ⟨fresh, rest⟩ := List.nodup_cons.mp unique
    by_cases eq : i = j
    · subst i
      have keep : ids.filter (fun i => i != j) = ids := by
        apply List.filter_eq_self.mpr
        intro i hi
        exact bne_iff_ne.mpr fun h => fresh (h ▸ hi)
      simp [keep]
    · have seen := (List.mem_cons.mp member).resolve_left (Ne.symm eq)
      rw [List.filter_cons_of_pos (p := fun i => i != j) (bne_iff_ne.mpr eq),
        List.map_cons, List.map_cons,
        List.sum_cons, List.sum_cons, ih rest seen]
      grind

private theorem others_eq {a b : Row} (k j : Nat)
    (same : ∀ i, i ≠ j → a i = b i) : others k j a = others k j b := by
  unfold others
  exact congrArg List.sum (List.map_congr_left fun i hi =>
    same i (bne_iff_ne.mp (List.mem_filter.mp hi).2))

private def mask (j : Nat) (x : Row) : Row := fun i => if i = j then 0 else x i

private theorem masked_mass (valid : Nonnegative k x) (inside : j < k) :
    Nonnegative k (mask j x) ∧ mass k (mask j x) = others k j x := by
  constructor
  · intro i hi
    unfold mask
    split
    · exact Rat.le_refl
    · exact valid i hi
  · rw [split_mass _ inside, show mask j x j = 0 by simp [mask], Rat.zero_add]
    exact others_eq k j fun i ne => by simp [mask, ne]

theorem remaining_mass (valid : Nonnegative k x) (inside : j < k) :
    0 ≤ others k j x ∧ ∀ i < k, i ≠ j → x i ≤ others k j x := by
  obtain ⟨h, eq⟩ := masked_mass valid inside
  obtain ⟨lo, bound⟩ := mass_bounds h
  rw [eq] at lo bound
  refine ⟨lo, ?_⟩
  intro i hi ne
  simpa [mask, ne] using bound i hi

-- There may be multiple maxima, and a rounded exponential may be zero.
structure Shifted (k w : Nat) (x : Row) : Prop where
  inside : w < k
  unit : x w = 1
  bounds : ∀ i < k, 0 ≤ x i ∧ x i ≤ 1

private theorem Shifted.nn (s : Shifted k w x) : Nonnegative k x :=
  fun i hi => (s.bounds i hi).1

theorem tail_denominator (s : Shifted k w x) :
    mass k x = 1 + others k w x ∧ 1 ≤ mass k x := by
  have lower := (mass_bounds s.nn).2 w s.inside
  rw [s.unit] at lower
  exact ⟨by rw [split_mass x s.inside, s.unit], lower⟩

private theorem Shifted.pos (s : Shifted k w x) : 0 < mass k x := by
  have := (tail_denominator s).2
  grind

def probabilities (k w : Nat) (x : Row) : Row := fun j => x j / (1 + others k w x)

theorem tail_row (s : Shifted k w x) :
    probabilities k w x = share k x ∧ Distribution k (probabilities k w x) ∧
      first k (probabilities k w x) = first k x := by
  have eq : probabilities k w x = share k x := by
    unfold probabilities share
    rw [(tail_denominator s).1]
  have best := (normalized_winner (Nat.zero_lt_of_lt s.inside) s.nn).1
  rw [normalize, ite_eq_right (Rat.ne_of_gt s.pos)] at best
  rw [eq]
  exact ⟨rfl, (positive_row s.nn s.pos).1, best⟩

-- The same scalar log1p(tail) is used for every class. Treat it as
-- supplied: neither the order nor the sign check requires logarithms.
def logRow (z : Row) (w : Nat) (offset : Rat) : Row :=
  fun i => z i - z w - offset

theorem log_row (z : Row) (w : Nat) (offset : Rat) (i j : Nat) :
    logRow z w offset i - logRow z w offset j = z i - z j ∧
    (logRow z w offset i ≤ logRow z w offset j ↔ z i ≤ z j) ∧
    (logRow z w offset i = logRow z w offset j ↔ z i = z j) := by
  unfold logRow
  grind

theorem loss_offset (z : Row) (w y : Nat) (offset : Rat)
    (top : z y ≤ z w) (nn : 0 ≤ offset) :
    let loss := z w - z y + offset
    loss = -logRow z w offset y ∧ offset ≤ loss ∧
      (loss = 0 ↔ z y = z w ∧ offset = 0) := by
  unfold logRow
  grind

-- SAMME divides its centered class scores by k-1. Removing the common
-- offset before shifting by the winning score leaves every gap intact.
theorem samme_gap (fraction : Row) (n : Rat) (i w : Nat) :
    let centered := fun j => ((n * fraction j - 1) / (n - 1)) / (n - 1)
    let scaled := fun j => fraction j * (n / ((n - 1) * (n - 1)))
    centered i - centered w = scaled i - scaled w := by
  simp only [Rat.div_def, Rat.inv_mul_rev]
  grind

-- dL/dz in src/logit.rs. When the truth wins, keep the small negative
-- component directly even if the computed head would round to one.
def residual (k w y : Nat) (x : Row) : Row := fun j =>
  if j = y then
    if y = w then -others k w x / (1 + others k w x)
    else probabilities k w x j - 1
  else probabilities k w x j

private theorem sub_zero (a : Rat) : a - 0 = a := by grind

theorem residual_formula (s : Shifted k w x) (y j : Nat) :
    residual k w y x j = share k x j - (if j = y then 1 else 0) := by
  rw [residual, (tail_row s).1]
  by_cases hit : j = y
  · subst j
    by_cases win : y = w
    · subst y
      have cancel := Rat.mul_inv_cancel _ (Rat.ne_of_gt s.pos)
      rw [(tail_denominator s).1] at cancel
      simp only [↓reduceIte, share, s.unit, (tail_denominator s).1, Rat.div_def]
      grind
    · simp [win]
  · simp [hit, sub_zero]

theorem balanced_residuals (s : Shifted k w x) (truth : y < k) :
    mass k (residual k w y x) = 0 := by
  have total := (positive_row s.nn s.pos).1.2
  have rest : others k y (residual k w y x) = others k y (share k x) :=
    others_eq k y fun i ne => by rw [residual_formula s, ite_eq_right ne, sub_zero]
  rw [split_mass _ truth] at total
  rw [split_mass _ truth, residual_formula s, rest, ite_eq_left rfl]
  grind

-- The MLP computes p - one_hot directly and scales all columns by
-- the same sample weight. Topic assignment uses the probability case.
theorem weighted_delta (s : Shifted k w x) (truth : y < k) (weight : Rat) :
    mass k (fun j => (share k x j - (if j = y then 1 else 0)) * weight) = 0 := by
  simp only [← residual_formula s, scaled_mass, balanced_residuals s truth, Rat.zero_mul]

theorem topic_assignment (s : Shifted k w x) (count : Rat) (nn : 0 ≤ count) :
    let assigned := fun j => share k x j * count
    mass k assigned = count ∧ ∀ j < k, 0 ≤ assigned j ∧ assigned j ≤ count := by
  have dist := (positive_row s.nn s.pos).1
  refine ⟨by rw [scaled_mass, dist.2, Rat.one_mul], ?_⟩
  intro j inside
  obtain ⟨lo, hi⟩ := probability_bounds dist j inside
  exact ⟨Rat.mul_nonneg lo nn, by simpa [Rat.one_mul] using Rat.mul_le_mul_of_nonneg_right hi nn⟩

theorem tied_maxima {v : Nat} (a : Shifted k w x) (b : Shifted k v x) (y : Nat) :
    others k w x = others k v x ∧ probabilities k w x = probabilities k v x ∧
      residual k w y x = residual k v y x := by
  have t := (tail_denominator a).1.symm.trans (tail_denominator b).1
  refine ⟨by grind, (tail_row a).1.trans (tail_row b).1.symm, ?_⟩
  exact funext fun j => (residual_formula a y j).trans (residual_formula b y j).symm

-- If the omitted tail is positive the true winner still has a negative
-- gradient. A subtraction from a rounded unit probability can erase it.
theorem winning_residual (s : Shifted k w x) :
    residual k w w x w < 0 ↔ ∃ i < k, i ≠ w ∧ 0 < x i := by
  have zero : others k w x = 0 ↔ ∀ i < k, i ≠ w → x i = 0 := by
    obtain ⟨h, same⟩ := masked_mass s.nn s.inside
    rw [← same, zero_mass h]
    simp [mask]
  have bound := probability_bounds (positive_row s.nn s.pos).1 w s.inside
  have cancel : share k x w * mass k x = 1 :=
    ((positive_row s.nn s.pos).2 w).1.trans s.unit
  have denom := (tail_denominator s).1
  rw [residual_formula s, ite_eq_left rfl]
  constructor
  · intro negative
    apply Classical.byContradiction
    intro none
    have empty := zero.mpr fun i hi ne =>
      Rat.le_antisymm (Rat.not_lt.mp fun gt => none ⟨i, hi, ne, gt⟩) (s.nn i hi)
    rw [denom, empty, Rat.add_zero, Rat.mul_one] at cancel
    grind
  · rintro ⟨i, hi, ne, gt⟩
    have lower := (remaining_mass s.nn s.inside).2 i hi ne
    grind

-- Two columns at most need a second pass over the scores, regardless
-- of class count. The cutoff can be any value at least 1/2.
theorem exceptional_columns (s : Shifted k w x) (inside : j < k)
    (cut : Rat) (high : 1 ≤ cut + cut)
    (rare : cut < (residual k w y x j).abs) : j = y ∨ j = w := by
  by_cases truth : j = y
  · exact Or.inl truth
  by_cases winner : j = w
  · exact Or.inr winner
  have bound := (positive_row s.nn s.pos).1.1 j inside
  rw [residual_formula s, ite_eq_right truth, sub_zero, Rat.abs_of_nonneg bound] at rare
  have tooLarge := Rat.mul_lt_mul_of_pos_right rare s.pos
  rw [((positive_row s.nn s.pos).2 j).1] at tooLarge
  have lower := (remaining_mass s.nn inside).2 w s.inside (Ne.symm winner)
  rw [s.unit] at lower
  have h := Rat.mul_le_mul_of_nonneg_right high (Rat.le_of_lt s.pos)
  have eq := split_mass x inside
  have upper := (s.bounds j inside).2
  grind

-- This is the diagonal of the loss Hessian. Classic boosting fits
-- negative gradients; histogram boosting accumulates positive gradients.
def curvature (p : Rat) := p * (1 - p)

theorem residual_curvature (p : Rat) (lo : 0 ≤ p) (hi : p ≤ 1) (g : Rat)
    (label : g = p ∨ g = p - 1) :
    curvature g.abs = curvature p ∧ curvature (-g).abs = curvature p := by
  rw [Rat.abs_neg, and_self]
  rcases label with h | h
  · rw [h, Rat.abs_of_nonneg lo]
  · rw [Rat.abs_of_nonpos (by grind)]
    unfold curvature
    grind

theorem curvature_bounds (p : Rat) (lo : 0 ≤ p) (hi : p ≤ 1) :
    0 ≤ curvature p ∧ 4 * curvature p ≤ 1 ∧
    (curvature p = 0 ↔ p = 0 ∨ p = 1) ∧ (4 * curvature p = 1 ↔ p + p = 1) := by
  have square (a : Rat) : 0 ≤ a * a := by
    cases Rat.le_total (a := 0) (b := a) with
    | inl h => exact Rat.mul_nonneg h h
    | inr h =>
      have pos : 0 ≤ -a := by grind
      have := Rat.mul_nonneg pos pos
      grind
  have h := square (p + p - 1)
  have eq := Rat.mul_eq_zero (a := p + p - 1) (b := p + p - 1)
  unfold curvature
  refine ⟨Rat.mul_nonneg lo (by grind), by grind, ?_, by grind⟩
  rw [Rat.mul_eq_zero]
  grind

-- Recomputing the smaller side from a frozen row needs no label. This
-- proof permits either choice at equality and zero mass on either side.
def small (own rest : Rat) := min own rest / (own + rest)

theorem small_side (own rest : Rat) (lo : 0 ≤ own) (hi : 0 ≤ rest)
    (total : 0 < own + rest) :
    let p := own / (own + rest)
    let q := small own rest
    0 ≤ q ∧ q + q ≤ 1 ∧ (q = p ∨ q = 1 - p) ∧
      curvature q = curvature p ∧ (0 < q ↔ 0 < own ∧ 0 < rest) := by
  have cancel := Rat.mul_inv_cancel _ (Rat.ne_of_gt total)
  have pos := Rat.inv_pos.mpr total
  have nonneg := Rat.le_of_lt pos
  have a := Rat.mul_nonneg lo nonneg
  have b := Rat.mul_nonneg hi nonneg
  have az := Rat.mul_eq_zero (a := own) (b := (own + rest)⁻¹)
  have bz := Rat.mul_eq_zero (a := rest) (b := (own + rest)⁻¹)
  simp only [small, Rat.min_def, Rat.div_def, curvature]
  split
  · next h =>
      have := Rat.mul_le_mul_of_nonneg_right h nonneg
      grind
  · next h =>
      have := Rat.mul_le_mul_of_nonneg_right (by grind : rest ≤ own) nonneg
      grind

-- Rust branches on a rounded residual. The exact identity holds for
-- *any* choice of branch, so the cutoff itself needs no accuracy claim.
def factor (g own rest : Rat) (recover : Bool) :=
  if recover then small own rest else g.abs

theorem multiclass_curvature (s : Shifted k w x) (inside : j < k)
    (y : Nat) (recover : Bool) :
    let g := residual k w y x j
    let q := fun v => factor v (x j) (others k j x) recover
    curvature (q g) = curvature (share k x j) ∧
    curvature (q (-g)) = curvature (share k x j) := by
  obtain ⟨lo, hi⟩ := probability_bounds (positive_row s.nn s.pos).1 j inside
  intro g q
  cases recover
  · apply residual_curvature _ lo hi
    rw [show g = _ from residual_formula s y j]
    split <;> grind
  · have pos := s.pos
    rw [split_mass x inside] at pos
    have h := (small_side _ _ (s.nn j inside) (remaining_mass s.nn inside).1 pos).2.2.2.1
    rw [← split_mass x inside] at h
    exact ⟨h, h⟩

-- The sign test in binary_loss selects the tail for a correct sign.
-- At score zero the supplied tail is one, so either numerator agrees.
def binaryGradient (t : Rat) (negative truth : Bool) :=
  (if truth then -(if negative then 1 else t) else if negative then t else 1) / (1 + t)

theorem binary_residual (t : Rat) (negative truth : Bool) (lo : 0 ≤ t) :
    binaryGradient t negative truth =
      (if negative then t else 1) / (1 + t) - (if truth then 1 else 0) := by
  have cancel := Rat.mul_inv_cancel (1 + t) (by grind)
  cases negative <;> cases truth <;> simp only [binaryGradient, Bool.false_eq_true,
    ↓reduceIte, Rat.div_def] <;> grind

theorem binary_curvature (t : Rat) (negative truth recover : Bool) (lo : 0 ≤ t) :
    let g := binaryGradient t negative truth
    let p := (if negative then t else 1) / (1 + t)
    let q := fun v : Rat => if recover then t / (1 + t) else v.abs
    curvature (q g) = curvature p ∧ curvature (q (-g)) = curvature p := by
  intro g p q
  have cancel := Rat.mul_inv_cancel (1 + t) (by grind)
  have pos := Rat.inv_pos.mpr (by grind : 0 < 1 + t)
  have nn := Rat.mul_nonneg lo (Rat.le_of_lt pos)
  have bounds : 0 ≤ p ∧ p ≤ 1 := by
    unfold p
    rw [Rat.div_def]
    split <;> grind
  cases recover
  · apply residual_curvature _ bounds.1 bounds.2
    rw [show g = _ from binary_residual t negative truth lo]
    split <;> grind
  · change curvature (t / (1 + t)) = p * (1 - p) ∧ curvature (t / (1 + t)) = p * (1 - p)
    rw [and_self]
    simp only [curvature, p, Rat.div_def]
    split <;> grind

-- The two observations in tests/boosting.rs share their features and
-- weight but have opposite labels. This is the unshrunk Newton update
-- before any multiclass correction or minimum-curvature guard.
theorem conflicting_pair (t weight : Rat) (tail : 0 < t) (positive : 0 < weight) :
    let p := 1 / (1 + t)
    let h := weight * curvature p
    0 < h ∧ (weight * (1 - p) - weight * p) / (h + h) = (t - t⁻¹) / 2 := by
  intro p h
  have denom : 0 < 1 + t := by grind
  have unit : p * (1 + t) = 1 := Rat.div_mul_cancel (Rat.ne_of_gt denom)
  have head : 0 < p := by
    rw [show p = _ from Rat.div_def 1 (1 + t), Rat.one_mul]
    exact Rat.inv_pos.mpr denom
  have rest : 1 - p = p * t := by grind
  have pos : 0 < h := Rat.mul_pos positive (Rat.mul_pos head (rest.symm ▸ Rat.mul_pos head tail))
  refine ⟨pos, ?_⟩
  have cancel := Rat.mul_inv_cancel t (Rat.ne_of_gt tail)
  have eq : weight * (1 - p) - weight * p = (t - t⁻¹) / 2 * (h + h) := by
    have half := Rat.div_mul_cancel (a := t - t⁻¹) (b := 2) (by decide)
    unfold h curvature
    grind
  rw [eq, Rat.mul_div_cancel (by grind)]

end LogitTail
