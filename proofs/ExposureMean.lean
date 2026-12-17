import FoldWeights

namespace ExposureMean

open Voting

-- Each target is paired with its own exposure. The admission rule is
-- about the raw signs, before conversion of the normalized shares to f64.
abbrev Rows := List (Rat × Rat)
def shares (rows : Rows) := rows.map fun e => (e.1, e.2 / total rows)
def mean (rows : Rows) := numerator rows / total rows

private theorem sign_total (rows : Rows) :
    ((∀ e ∈ rows, 0 ≤ e.2) → 0 ≤ total rows) ∧
    ((∀ e ∈ rows, e.2 ≤ 0) → total rows ≤ 0) := by
  induction rows with
  | nil => simp [total]
  | cons e rows ih =>
    simp only [total, List.map_cons, List.sum_cons, List.forall_mem_cons] at ih ⊢
    grind

private theorem share_sign (w t : Rat) (nz : t ≠ 0) :
    (0 ≤ w / t ↔ (0 < t ∧ 0 ≤ w) ∨ (t < 0 ∧ w ≤ 0)) := by
  have eq := Rat.div_mul_cancel (a := w) nz
  by_cases pos : 0 < t
  · have up := Rat.le_of_lt pos
    constructor
    · intro h
      exact .inl ⟨pos, eq ▸ Rat.mul_nonneg h up⟩
    · intro h
      apply Rat.le_of_mul_le_mul_right _ pos
      rw [Rat.zero_mul, eq]
      grind
  · have down : 0 < -t := by grind
    constructor
    · intro h
      have := Rat.mul_nonneg h (Rat.le_of_lt down)
      rw [Rat.mul_neg, eq] at this
      grind
    · intro h
      apply Rat.le_of_mul_le_mul_right _ down
      rw [Rat.zero_mul, Rat.mul_neg, eq]
      grind

theorem common_sign (rows : Rows) (nz : total rows ≠ 0) :
    (∀ e ∈ shares rows, 0 ≤ e.2) ↔
      (∀ e ∈ rows, 0 ≤ e.2) ∨ (∀ e ∈ rows, e.2 ≤ 0) := by
  simp only [shares, List.forall_mem_map, share_sign _ _ nz]
  have := sign_total rows
  by_cases pos : 0 < total rows <;> grind

theorem zero_share (w t : Rat) (nz : t ≠ 0) : w / t = 0 ↔ w = 0 := by
  constructor
  · intro h
    rw [← Rat.div_mul_cancel (a := w) nz, h, Rat.zero_mul]
  · intro h
    rw [h, Rat.div_def, Rat.zero_mul]

private theorem rescaled (rows : Rows) (d : Rat) :
    let xs := rows.map fun e => (e.1, e.2 / d)
    total xs = total rows / d ∧ numerator xs = numerator rows / d := by
  induction rows with
  | nil => simp [total, numerator, Rat.div_def]
  | cons e rows ih =>
    simp only [total, numerator, List.map_cons, List.sum_cons, Rat.div_def] at ih ⊢
    grind

theorem unit_mass (rows : Rows) (nz : total rows ≠ 0) :
    total (shares rows) = 1 ∧ numerator (shares rows) = mean rows := by
  have h := rescaled rows (total rows)
  exact ⟨h.1.trans (by rw [Rat.div_def, Rat.mul_inv_cancel _ nz]), h.2⟩

-- After normalization we can remove zeros without changing the denominator
-- or the target total. This does not allow skipping domain checks.
theorem masked_mean (rows : Rows) (nz : total rows ≠ 0) :
    mean (FoldWeights.contributing (shares rows)) = mean rows := by
  obtain ⟨mass, num⟩ := unit_mass rows nz
  obtain ⟨same, keep⟩ := FoldWeights.zero_rows (shares rows)
  rw [mean, same, keep, mass, num]
  simpa only [Rat.mul_one] using Rat.mul_div_cancel (a := mean rows) (by decide : (1 : Rat) ≠ 0)

theorem order_invariant {xs ys : Rows} (p : xs.Perm ys) : mean xs = mean ys := by
  have eq (f : Rat × Rat → Rat) : (xs.map f).sum = (ys.map f).sum := by
    rw [List.sum_eq_foldl, List.sum_eq_foldl]
    exact (p.map f).foldl_eq' (by intros; grind) _
  rw [mean, mean, numerator, total, eq, eq]
  rfl

-- A positive rate can be tiny and still be the only contribution to a
-- positive intercept. These rows are already in nonnegative share units.
theorem positive_mean (rows : Rows) (mass : 0 < total rows)
    (valid : ∀ e ∈ rows, 0 ≤ e.1 ∧ 0 ≤ e.2) :
    0 < mean rows ↔ ∃ e ∈ rows, 0 < e.1 ∧ 0 < e.2 := by
  have weighted (xs : Rows) (ok : ∀ e ∈ xs, 0 ≤ e.1 ∧ 0 ≤ e.2) :
      0 ≤ numerator xs ∧ (0 < numerator xs ↔ ∃ e ∈ xs, 0 < e.1 ∧ 0 < e.2) := by
    induction xs with
    | nil => simp [numerator]
    | cons e xs ih =>
      obtain ⟨⟨a,b⟩, tail⟩ := List.forall_mem_cons.mp ok
      have prod := Rat.mul_nonneg a b
      have zero := Rat.mul_eq_zero (a := e.1) (b := e.2)
      specialize ih tail
      simp only [numerator, List.map_cons, List.sum_cons] at ih ⊢
      grind
  rw [← (weighted rows valid).2, mean]
  constructor
  · intro pos
    simpa only [Rat.div_mul_cancel (Rat.ne_of_gt mass)] using Rat.mul_pos pos mass
  · intro pos
    rw [Rat.div_def]
    exact Rat.mul_pos pos (Rat.inv_pos.mpr mass)

def offset (rows : Rows) (origin : Rat) :=
  mean (rows.map fun e => (e.1 - origin, e.2))

theorem mean_offset (rows : Rows) (nz : total rows ≠ 0) (origin : Rat) :
    offset rows origin = mean rows - origin := by
  have shift (xs : Rows) :
      numerator (xs.map fun e => (e.1 - origin, e.2)) =
        numerator xs - origin * total xs := by
    induction xs with
    | nil => simp [numerator, total]; grind
    | cons e xs ih =>
      simp only [numerator, total, List.map_cons, List.sum_cons] at ih ⊢
      grind
  have same : total (rows.map fun e => (e.1 - origin, e.2)) = total rows := by
    simp [total, Function.comp_def]
  rw [offset, mean, same, shift, mean]
  have := Rat.mul_inv_cancel _ nz
  simp only [Rat.div_def]
  grind

theorem centered_residual (rows : Rows) (nz : total rows ≠ 0) (origin y : Rat) :
    offset rows origin - (y - origin) = mean rows - y := by
  rw [mean_offset rows nz]
  grind

-- Log-link slopes for an intercept-only group. The multipliers are
-- one for Poisson, and 1/μ for Gamma. The optimizer supplies the means.
def slope (rows : Rows) (mu factor : Rat) :=
  (rows.map fun e => (mu - e.1) * factor * e.2).sum

theorem group_slope (rows : Rows) (mu factor : Rat) :
    slope rows mu factor = (mu * total rows - numerator rows) * factor := by
  induction rows with
  | nil => simp [slope, numerator, total, Rat.sub_self]
  | cons e rows ih =>
    simp only [slope, total, numerator, List.map_cons, List.sum_cons] at ih ⊢
    grind

theorem stationary_mean (rows : Rows) (nz : total rows ≠ 0)
    (mu factor : Rat) (active : factor ≠ 0) :
    slope rows mu factor = 0 ↔ mu = mean rows := by
  rw [group_slope, Rat.mul_eq_zero, mean]
  constructor
  · intro eq
    have same : mu * total rows = numerator rows := by grind
    rw [← same, Rat.mul_div_cancel nz]
  · intro eq
    rw [eq, Rat.div_mul_cancel nz]
    grind

theorem gamma_slope (w y mu : Rat) :
    ((mu-y)/mu) * w = (w*(mu-y))/mu ∧ ((mu-y)/mu) * w = (w/mu)*(mu-y) := by
  simp only [Rat.div_def]
  constructor <;> grind

end ExposureMean
