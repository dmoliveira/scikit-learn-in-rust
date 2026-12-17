import ExposureMean

namespace RateDeviance

open ExposureMean Voting

-- Half deviances. The log table is an input, so the algebra also
-- applies to supplied approximations. The value at a zero Poisson
-- target is immaterial; Gamma requires positive responses.
abbrev Loss := Rat → Rat → Rat
def poisson (log : Rat → Rat) (y mu : Rat) := mu - y - y * (log mu - log y)
def gamma (log : Rat → Rat) (y mu : Rat) := log mu - log y - (mu - y) / mu
def constant (d : Loss) (rows : Rows) (mu : Rat) :=
  (rows.map fun e => e.2 * d e.1 mu).sum

-- If changing a constant prediction changes every row's loss by an
-- affine function of the target, only the weighted mean matters.
theorem affine_change (rows : Rows) (d : Loss) (m q c : Rat)
    (rule : ∀ y, d y q - d y m = d m q + c * (y - m)) :
    constant d rows q - constant d rows m =
      total rows * d m q + c * (numerator rows - m * total rows) := by
  induction rows with
  | nil => simp [constant, total, numerator, Rat.sub_self, Rat.add_zero]
  | cons e rows ih =>
    have := congrArg (e.2 * ·) (rule e.1)
    simp only [constant, total, numerator, List.map_cons, List.sum_cons] at ih ⊢
    grind

theorem poisson_change (rows : Rows) (nz : total rows ≠ 0) (log : Rat → Rat) (q : Rat) :
    constant (poisson log) rows q - constant (poisson log) rows (mean rows) =
      total rows * poisson log (mean rows) q := by
  have rule (y : Rat) : poisson log y q - poisson log y (mean rows) =
      poisson log (mean rows) q + (log (mean rows) - log q) * (y - mean rows) := by
    unfold poisson
    grind
  rw [affine_change _ _ _ _ _ rule, mean, Rat.div_mul_cancel nz]
  grind

theorem gamma_change (rows : Rows) (nz : total rows ≠ 0) (log : Rat → Rat)
    (q : Rat) (valid : mean rows ≠ 0) :
    constant (gamma log) rows q - constant (gamma log) rows (mean rows) =
      total rows * gamma log (mean rows) q := by
  have rule (y : Rat) : gamma log y q - gamma log y (mean rows) =
      gamma log (mean rows) q + (q⁻¹ - (mean rows)⁻¹) * (y - mean rows) := by
    have := Rat.mul_inv_cancel _ valid
    simp only [gamma, Rat.div_def]
    grind
  rw [affine_change _ _ _ _ _ rule, mean, Rat.div_mul_cancel nz]
  grind

-- Supply only the log bounds at the two positive means being compared.
-- The same pair of strict bounds proves strict improvement for both
-- families, without requiring a rational implementation of log.
theorem best_constant (rows : Rows) (mass : 0 < total rows) (log : Rat → Rat)
    (q : Rat) (pos : 0 < mean rows)
    (lower : (q - mean rows) / q < log q - log (mean rows))
    (upper : log q - log (mean rows) < (q - mean rows) / mean rows) :
    constant (poisson log) rows (mean rows) < constant (poisson log) rows q ∧
    constant (gamma log) rows (mean rows) < constant (gamma log) rows q := by
  have nz := Rat.ne_of_gt mass
  have m := Rat.ne_of_gt pos
  have h := Rat.mul_lt_mul_of_pos_right upper pos
  rw [Rat.div_mul_cancel m] at h
  have p := Rat.mul_pos mass (show 0 < poisson log (mean rows) q by unfold poisson; grind)
  have g := Rat.mul_pos mass (show 0 < gamma log (mean rows) q by unfold gamma; grind)
  rw [← poisson_change rows nz] at p
  rw [← gamma_change rows nz log q m] at g
  grind

-- Two ways to apply an exposure before forming an unrepresentable
-- unit loss. No error bound for floating-point products is implied.
theorem weighted_poisson (log : Rat → Rat) (y mu w : Rat) :
    w * poisson log y mu = w * (mu - y) - (w * y) * (log mu - log y) := by
  unfold poisson
  grind

theorem weighted_gamma (log : Rat → Rat) (y mu w : Rat) :
    w * gamma log y mu = w * (log mu - log y) - (w * (mu - y)) / mu := by
  simp only [gamma, Rat.div_def]
  grind

-- The small-residual paths both use r - log(1+r), with opposite
-- choices of numerator and response unit. Assume the log differences.
theorem poisson_remainder (log : Rat → Rat) (y mu : Rat) (pos : 0 < y) :
    let r := (mu-y)/y
    1+r = mu/y ∧ poisson log y mu = y * (r - (log mu - log y)) := by
  have := Rat.mul_inv_cancel _ (Rat.ne_of_gt pos)
  simp only [poisson, Rat.div_def]
  constructor <;> grind

theorem gamma_remainder (log : Rat → Rat) (y mu : Rat) (pos : 0 < mu) :
    let r := -(mu-y)/mu
    1+r = y/mu ∧ gamma log y mu = r - (log y - log mu) := by
  have := Rat.mul_inv_cancel _ (Rat.ne_of_gt pos)
  simp only [gamma, Rat.div_def]
  constructor <;> grind

-- Power 3/2: rationalize the root gap before squaring. Any nonzero
-- supplied sum of roots suffices, including when one root is zero.
theorem rational_gap (y mu r m : Rat) (target : r*r = y) (pred : m*m = mu)
    (valid : m+r ≠ 0) :
    let gap := (mu-y)/(m+r)
    gap = m-r ∧ 2*(gap/m)*gap = 2*(m-r)*(m-r)/m := by
  have diff : mu-y = (m-r)*(m+r) := by grind
  rw [diff, Rat.mul_div_cancel valid]
  simp only [Rat.div_def, true_and]
  grind

theorem mean_units (rows : Rows) (s : Rat) :
    mean (rows.map fun e => (s * e.1, e.2)) = s * mean rows := by
  have sums : numerator (rows.map fun e => (s * e.1, e.2)) = s * numerator rows := by
    induction rows with
    | nil => simp [numerator]
    | cons e rows ih =>
      simp only [numerator, List.map_cons, List.sum_cons] at ih ⊢
      grind
  have mass : total (rows.map fun e => (s * e.1, e.2)) = total rows := by
    simp [total, Function.comp_def]
  rw [mean, mass, sums, mean, Rat.div_def, Rat.div_def, Rat.mul_assoc]

theorem poisson_units (log : Rat → Rat) (y mu s : Rat)
    (same : y = 0 ∨ log (s*mu) - log (s*y) = log mu - log y) :
    poisson log (s*y) (s*mu) = s * poisson log y mu := by
  unfold poisson
  rcases same with eq | eq <;> rw [eq] <;> grind

private theorem scale_ratio (a b s : Rat) (unit : s ≠ 0) (nz : b ≠ 0) :
    s*a/(s*b) = a/b := by
  have eq : s*a = a/b * (s*b) := by
    rw [Rat.mul_comm s b, ← Rat.mul_assoc, Rat.div_mul_cancel nz, Rat.mul_comm]
  rw [eq, Rat.mul_div_cancel (by simp [Rat.mul_eq_zero, unit, nz])]

theorem gamma_units (log : Rat → Rat) (y mu s : Rat) (unit : s ≠ 0) (nz : mu ≠ 0)
    (same : log (s*mu) - log (s*y) = log mu - log y) :
    gamma log (s*y) (s*mu) = gamma log y mu := by
  rw [gamma, gamma, same, show s*mu-s*y = s*(mu-y) by grind, scale_ratio _ _ _ unit nz]

-- The D² numerator uses predictions varying by row. The denominator
-- uses one constant. Both totals use the original exposure assignments.
abbrev Batch := List (Rat × Rat × Rat)
def risk (d : Loss) (rows : Batch) := (rows.map fun (y,q,w) => w * d y q).sum
def resize (s : Rat) (rows : Batch) := rows.map fun (y,q,w) => (s*y,s*q,w)

theorem risk_units (rows : Batch) (d : Loss) (s factor : Rat)
    (scale : ∀ e ∈ rows, d (s*e.1) (s*e.2.1) = factor * d e.1 e.2.1) :
    risk d (resize s rows) = factor * risk d rows := by
  induction rows with
  | nil => simp [risk, resize]
  | cons e rows ih =>
    obtain ⟨eq, tail⟩ := List.forall_mem_cons.mp scale
    specialize ih tail
    simp only [risk, resize, List.map_cons, List.sum_cons] at ih ⊢
    rw [eq]
    grind

theorem score_units (model baseline : Batch) (d : Loss) (s factor : Rat)
    (nonzero : factor ≠ 0) (varies : risk d baseline ≠ 0)
    (scale : ∀ e ∈ model ++ baseline, d (s*e.1) (s*e.2.1) = factor * d e.1 e.2.1) :
    1 - risk d (resize s model) / risk d (resize s baseline) =
    1 - risk d model / risk d baseline := by
  rw [risk_units model d s factor (fun e h => scale e (List.mem_append_left _ h)),
      risk_units baseline d s factor (fun e h => scale e (List.mem_append_right _ h)),
      scale_ratio _ _ _ nonzero varies]

-- At power zero, predicting the first target for both rows scores
-- exactly -w when the weights are 1 and w. The weighted mean need not
-- be representable at the precision of either response.
theorem two_rates (a b w m : Rat) (diff : a ≠ b) (pos : 0 < w)
    (balance : m * (1+w) = a + w*b) :
    1 - (w*(a-b)*(a-b))/((m-a)*(m-a) + w*(m-b)*(m-b)) = -w := by
  let base := (m-a)*(m-a) + w*(m-b)*(m-b)
  have losses : w*(a-b)*(a-b) = (1+w)*base := by
    have := congrArg (· * (m-a+w*(m-b))) balance
    unfold base
    grind
  have h : w*(a-b)*(a-b) ≠ 0 := by
    simp only [ne_eq, Rat.mul_eq_zero]
    grind
  rw [losses, Rat.mul_div_cancel (show base ≠ 0 by grind)]
  grind

end RateDeviance
