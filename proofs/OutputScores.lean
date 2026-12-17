import RegressionScatter

namespace OutputScores

open Voting RegressionScatter

-- The inner list contains the response scores for one penalty in one
-- validation fold. The outer average is over folds, not over raw errors.
def copies (k : Nat) (xs : List Rat) := xs.flatMap fun x => List.replicate k x

theorem copied_totals (k : Nat) (xs : List Rat) :
    (copies k xs).length = xs.length * k ∧ (copies k xs).sum = xs.sum * k := by
  have repeated (x : Rat) (n : Nat) : (List.replicate n x).sum = x * n := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [List.replicate_succ, List.sum_cons, ih, Rat.natCast_add, Rat.natCast_ofNat]
      grind
  induction xs with
  | nil => simp [copies]
  | cons x xs ih =>
    simp only [copies, List.flatMap_cons, List.length_append, List.length_replicate,
      List.sum_append, List.length_cons, List.sum_cons, repeated] at ih ⊢
    rw [ih.1, ih.2, Nat.succ_mul, Rat.add_mul]
    exact ⟨Nat.add_comm _ _, rfl⟩

theorem copied_mean (k : Nat) (pos : 0 < k) (xs : List Rat) :
    FoldMeans.mean (copies k xs) = FoldMeans.mean xs := by
  obtain ⟨count, sum⟩ := copied_totals k xs
  have inv := Rat.mul_inv_cancel _ (Rat.ne_of_gt (Rat.natCast_pos.mpr pos))
  simp only [FoldMeans.mean, count, sum, Rat.natCast_mul, Rat.div_def, Rat.inv_mul_rev]
  grind

theorem output_order {xs ys : List Rat} (p : xs.Perm ys) :
    FoldMeans.mean xs = FoldMeans.mean ys := by
  have eq : xs.sum = ys.sum := by
    rw [List.sum_eq_foldl, List.sum_eq_foldl]
    exact p.foldl_eq' (by intros; grind) _
  rw [FoldMeans.mean, FoldMeans.mean, eq, p.length_eq]

def validation (scores : List (List Rat)) := FoldMeans.mean (scores.map FoldMeans.mean)

theorem copied_folds (k : Nat) (pos : 0 < k) (scores : List (List Rat)) :
    validation (scores.map (copies k)) = validation scores := by
  simp [validation, Function.comp_def, copied_mean k pos]

-- Preserve the candidate itself, including on ties, in the first-best
-- scan. The predictions are given; copying inputs to a solver need not
-- yield bit-identical predictions.
theorem copied_winner {A : Type} (scores : A → List (List Rat)) (k : Nat) (pos : 0 < k)
    (first : A) (rest : List A) :
    FoldMeans.scan (fun a => validation ((scores a).map (copies k))) first rest =
    FoldMeans.scan (fun a => validation (scores a)) first rest := by
  simp only [copied_folds k pos]

-- Custom weights apply to the final per-column scores. The interval
-- used by the implementation needs to cover only contributing columns.
theorem active_interval (xs : ExposureMean.Rows) (lo hi : Rat) (pos : 0 < total xs)
    (ok : ∀ x ∈ xs, 0 ≤ x.2 ∧ (x.2 ≠ 0 → lo ≤ x.1 ∧ x.1 ≤ hi)) :
    lo ≤ ExposureMean.mean xs ∧ ExposureMean.mean xs ≤ hi := by
  obtain ⟨mass, dot⟩ := FoldWeights.zero_rows xs
  obtain ⟨m, eq, lower, upper⟩ := voting_bounds (FoldWeights.contributing xs) lo hi
    (mass ▸ pos) (by
      intro x mem
      simp [FoldWeights.contributing] at mem
      exact ⟨(ok x mem.1).1, (ok x mem.1).2 mem.2⟩)
  simp [average, mass, dot, Rat.ne_of_gt pos] at eq
  rw [ExposureMean.mean, eq]
  exact ⟨lower, upper⟩

theorem opposite_columns (a b : Rat) :
    ExposureMean.mean [(1,a), (1,b), (-1,a)] = b / (2*a+b) := by
  simp only [ExposureMean.mean, numerator, total, List.map_cons, List.map_nil, List.sum_cons,
    List.sum_nil]
  congr 1 <;> grind

theorem common_units (dot mass unit : Rat) (nz : unit ≠ 0) :
    (dot/unit) / (mass/unit) = dot / mass := by
  simp only [Rat.div_def, Rat.inv_mul_rev, Rat.inv_inv]
  have := Rat.mul_inv_cancel _ nz
  grind

-- Columns are (loss, target scatter) pairs. R² uses raw squared loss;
-- explained variance uses residual scatter. Assume finite scores.
abbrev Columns := List (Rat × Rat)
def entries (xs : Columns) := xs.map fun p => (score p.1 p.2, p.2)
def included (xs : Columns) := (xs.map fun p => if p.2 = 0 then 0 else p.1).sum
def variance (xs : Columns) :=
  if xs.any (fun p => decide (0 < p.2)) then ExposureMean.mean (entries xs)
  else FoldMeans.mean ((entries xs).map Prod.fst)

theorem scatter_mass (xs : Columns) (valid : ∀ p ∈ xs, 0 ≤ p.2) :
    0 ≤ total xs ∧ (0 < total xs ↔ xs.any (fun p => decide (0 < p.2)) = true) := by
  induction xs with
  | nil => simp [total]
  | cons p xs ih =>
    obtain ⟨head, rest⟩ := List.forall_mem_cons.mp valid
    specialize ih rest
    simp only [total, List.map_cons, List.sum_cons, List.any_cons, Bool.or_eq_true,
      decide_eq_true_eq] at ih ⊢
    grind

theorem flat_fallback (xs : Columns) (flat : ∀ p ∈ xs, p.2 = 0) :
    variance xs = FoldMeans.mean (xs.map fun p => if p.1 = 0 then 1 else 0) := by
  have none : xs.any (fun p => decide (0 < p.2)) = false := by
    simp only [List.any_eq_false, decide_eq_true_eq]
    intro p hp
    simp [flat p hp]
  rw [variance, none, ite_eq_right (by decide), entries, List.map_map]
  exact congrArg FoldMeans.mean (List.map_congr_left fun p hp => by simp [score, flat p hp])

theorem weighted_totals (xs : Columns) :
    total (entries xs) = total xs ∧ numerator (entries xs) = total xs - included xs := by
  have term (loss s : Rat) : score loss s * s = s - (if s = 0 then 0 else loss) := by
    by_cases zero : s = 0
    · simp [zero, Rat.sub_self]
    rw [score, ite_eq_right zero, ite_eq_right zero]
    have := Rat.div_mul_cancel (a := loss) zero
    grind
  induction xs with
  | nil => simp [total, numerator, entries, included, Rat.sub_self]
  | cons p xs ih =>
    simp only [total, entries, numerator, included, List.map_cons, List.sum_cons, term] at ih ⊢
    exact ⟨by rw [ih.1], by rw [ih.2]; grind⟩

-- Do not pool the loss of a constant response into a nonconstant one.
theorem variance_ratio (xs : Columns) (valid : ∀ p ∈ xs, 0 ≤ p.2) (pos : 0 < total xs) :
    variance xs = 1 - included xs / total xs := by
  obtain ⟨mass, dot⟩ := weighted_totals xs
  rw [variance, ite_eq_left ((scatter_mass xs valid).2.mp pos), ExposureMean.mean, mass, dot]
  simp only [Rat.div_def]
  have := Rat.mul_inv_cancel _ (Rat.ne_of_gt pos)
  grind

theorem constant_ignored (xs : Columns) (valid : ∀ p ∈ xs, 0 ≤ p.2) (pos : 0 < total xs)
    (loss : Rat) : variance ((loss,0) :: xs) = variance xs := by
  rw [variance_ratio xs valid pos, variance_ratio _ (List.forall_mem_cons.mpr ⟨Rat.le_refl, valid⟩)
    (by simpa [total, Rat.zero_add] using pos)]
  simp [total, included, Rat.zero_add]

-- Original finite binary64 numbers in units of 2^-1074. Before
-- normalization a score may be signed; each weight is nonnegative.
set_option exponentiation.threshold 4520

abbrev Inputs := List (Int × Nat)
def rawMass (xs : Inputs) := (xs.map Prod.snd).sum
def rawDot (xs : Inputs) := (xs.map fun p => p.1 * (p.2 : Int)).sum
def Finite (xs : Inputs) := ∀ p ∈ xs, p.1.natAbs < 2^2098 ∧ p.2 < 2^2098

theorem digit_totals (xs : Inputs) (ok : Finite xs) :
    rawMass xs ≤ xs.length * 2^2098 ∧
    (rawDot xs).natAbs ≤ (2^2098 - 1) * rawMass xs := by
  induction xs with
  | nil =>
    simp only [rawMass, rawDot, List.map_nil, List.sum_nil, List.length_nil,
      Nat.zero_mul, Nat.mul_zero, Int.natAbs_zero, Nat.le_refl, and_self]
  | cons p xs ih =>
    obtain ⟨⟨hv, hw⟩, rest⟩ := List.forall_mem_cons.mp ok
    obtain ⟨hm, hd⟩ := ih rest
    have row := Nat.mul_le_mul_right p.2 (show p.1.natAbs ≤ 2^2098 - 1 by omega)
    have bound := Int.natAbs_add_le (p.1 * (p.2 : Int)) (rawDot xs)
    rw [Int.natAbs_mul, Int.natAbs_natCast] at bound
    rw [show rawMass (p :: xs) = p.2 + rawMass xs by simp [rawMass],
        show rawDot (p :: xs) = p.1 * p.2 + rawDot xs by simp [rawDot],
        List.length_cons, Nat.succ_mul, Nat.mul_add]
    omega

-- Products have two factors of 2^-1074; a mass term needs the
-- additional 1074-bit shift. Reserve 256 low bits for both readouts.
def paddedDot (xs : Inputs) := (rawDot xs).natAbs * 2^256
def paddedMass (xs : Inputs) := rawMass xs * 2^1330

theorem padded_bounds (xs : Inputs) (ok : Finite xs) (count : xs.length < 2^64)
    (pos : 0 < rawMass xs) :
    2^1330 ≤ paddedMass xs ∧ paddedMass xs < 2^3492 ∧
    paddedDot xs < paddedMass xs * 2^1024 ∧ paddedDot xs < 2^(226*20) := by
  obtain ⟨hm, hd⟩ := digit_totals xs ok
  unfold paddedMass paddedDot
  omega

def unit (dot mass : Nat) := max (mass.log2 - 128) (dot.log2 - 900)

-- The denominator has exponent in [-124,128], and the numerator
-- exponent is at most 900. In particular the chosen half-bit index
-- exists. Even for results near the subnormal boundary, underflow in
-- the numerator is not necessary before division.
theorem quotient_window (d w : Nat) (positive : 0 < d) (floor : 2^1330 ≤ w)
    (ratio : d < w * 2^1024) :
    1074 + 53 ≤ unit d w ∧ unit d w ≤ w.log2 + 124 ∧
    w.log2 ≤ unit d w + 128 ∧ d.log2 ≤ unit d w + 900 := by
  have lower := (Nat.le_log2 (show w ≠ 0 by omega)).mpr floor
  have upper : d.log2 < w.log2 + 1 + 1024 := by
    rw [Nat.log2_lt (by omega), Nat.pow_add]
    exact Nat.lt_trans ratio (Nat.mul_lt_mul_of_pos_right Nat.lt_log2_self (Nat.pow_pos (by decide)))
  unfold unit
  omega

theorem small_quotient (d w : Nat) (floor : 2^1330 ≤ w)
    (visible : w ≤ d * 2^1075) :
    unit d w ≤ d.log2 + 947 := by
  have upper : w.log2 < d.log2 + 1 + 1075 := by
    rw [Nat.log2_lt (by omega), Nat.pow_add]
    exact Nat.lt_of_le_of_lt visible
      (Nat.mul_lt_mul_of_pos_right Nat.lt_log2_self (Nat.pow_pos (by decide)))
  unfold unit
  omega

end OutputScores
