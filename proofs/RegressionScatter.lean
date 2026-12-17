import RateDeviance

namespace RegressionScatter

open ExposureMean Voting

-- One output at a time. A row carries the target (or the residual)
-- and its *original* weight. All operations here are exact rationals.
def square (x m : Rat) := (x-m)*(x-m)
def energy (xs : Rows) (m : Rat) := RateDeviance.constant square xs m
def scatter (xs : Rows) := energy xs (mean xs)

-- A direct second pass around any pivot differs from the best constant
-- fit by just one square. In particular the residual sum of squares uses
-- pivot zero for R², whereas explained variance removes the mean residual.
theorem recenter (xs : Rows) (mass : total xs ≠ 0) (pivot : Rat) :
    energy xs pivot = scatter xs + total xs * square (mean xs) pivot := by
  have rule (x : Rat) : square x pivot - square x (mean xs) =
      square (mean xs) pivot + 2*(mean xs - pivot)*(x-mean xs) := by
    unfold square
    grind
  have eq := RateDeviance.affine_change xs square (mean xs) pivot _ rule
  rw [show mean xs * total xs = numerator xs from Rat.div_mul_cancel mass] at eq
  unfold scatter energy
  grind

private theorem square_nonneg (x m : Rat) : 0 ≤ square x m := by
  rcases (Rat.le_total : (0 : Rat) ≤ x-m ∨ x-m ≤ 0) with h | h
  · exact Rat.mul_nonneg h h
  · have le : 0 ≤ -(x-m) := by grind
    have := Rat.mul_nonneg le le
    unfold square
    grind

theorem energy_zero (xs : Rows) (m : Rat) (valid : ∀ e ∈ xs, 0 ≤ e.2) :
    0 ≤ energy xs m ∧
    (energy xs m = 0 ↔ ∀ e ∈ xs, e.2 = 0 ∨ e.1 = m) := by
  induction xs with
  | nil => simp [energy, RateDeviance.constant]
  | cons e xs ih =>
    obtain ⟨head, tail⟩ := List.forall_mem_cons.mp valid
    obtain ⟨le, iff⟩ := ih tail
    have row := Rat.mul_nonneg head (square_nonneg e.1 m)
    have zero : e.2 * square e.1 m = 0 ↔ e.2 = 0 ∨ e.1 = m := by
      simp only [square, Rat.mul_eq_zero]
      grind
    rw [show energy (e :: xs) m = e.2 * square e.1 m + energy xs m by
          simp [energy, RateDeviance.constant], List.forall_mem_cons]
    exact ⟨Rat.add_nonneg row le, by grind⟩

theorem zero_scatter (xs : Rows) (valid : ∀ e ∈ xs, 0 ≤ e.2) :
    scatter xs = 0 ↔ ∀ e ∈ xs, e.2 ≠ 0 → e.1 = mean xs := by
  rw [scatter, (energy_zero xs _ valid).2]
  grind

theorem bias_gap (errors : Rows) (mass : 0 < total errors) :
    scatter errors ≤ energy errors 0 ∧
    (scatter errors = energy errors 0 ↔ mean errors = 0) := by
  rw [recenter errors (Rat.ne_of_gt mass)]
  have nonneg := Rat.mul_nonneg (Rat.le_of_lt mass) (square_nonneg (mean errors) 0)
  have zero : total errors * square (mean errors) 0 = 0 ↔ mean errors = 0 := by
    simp [square, Rat.mul_eq_zero, Rat.ne_of_gt mass]
    grind
  grind

theorem masked_rows (xs : Rows) :
    scatter (FoldWeights.contributing xs) = scatter xs := by
  obtain ⟨den, num⟩ := FoldWeights.zero_rows xs
  rw [scatter, mean, den, num, scatter, mean]
  suffices same : ∀ ys : Rows, ∀ m, energy (FoldWeights.contributing ys) m = energy ys m from
    same xs _
  intro ys m
  induction ys with
  | nil => rfl
  | cons p ys ih =>
    by_cases zero : p.2 = 0 <;>
      simp [energy, RateDeviance.constant, FoldWeights.contributing, zero, Rat.zero_add] at ih ⊢ <;>
      grind

def pooled (a b x y : Rat) := x + b/(a+b)*(y-x)
def between (a b x y : Rat) := a*(b/(a+b))*(y-x)*(y-x)

theorem merge_mean (xs ys : Rows) (left : 0 < total xs) (right : 0 < total ys) :
    mean (xs ++ ys) = pooled (total xs) (total ys) (mean xs) (mean ys) := by
  have nz : total xs + total ys ≠ 0 := by grind
  have ratio := Rat.div_mul_cancel (a := total ys) nz
  have la : mean xs * total xs = numerator xs := Rat.div_mul_cancel (Rat.ne_of_gt left)
  have rb : mean ys * total ys = numerator ys := Rat.div_mul_cancel (Rat.ne_of_gt right)
  have eq : pooled (total xs) (total ys) (mean xs) (mean ys) * (total xs + total ys) =
      numerator xs + numerator ys := by unfold pooled; grind
  rw [mean, show total (xs ++ ys) = total xs + total ys by simp [total, List.sum_append],
    show numerator (xs ++ ys) = numerator xs + numerator ys by simp [numerator, List.sum_append],
    ← eq, Rat.mul_div_cancel nz]

private theorem mean_cost (a b x y : Rat) (nz : a+b ≠ 0) :
    a * square x (pooled a b x y) + b * square y (pooled a b x y) = between a b x y := by
  have ratio := Rat.div_mul_cancel (a := b) nz
  unfold square pooled between
  grind

-- Apply the two independent second passes at the combined mean. The
-- same theorem merges target scatters and centered residual scatters.
theorem merge_scatter (xs ys : Rows) (left : 0 < total xs) (right : 0 < total ys) :
    scatter (xs ++ ys) = scatter xs + (scatter ys +
      between (total xs) (total ys) (mean xs) (mean ys)) := by
  have append (m : Rat) : energy (xs ++ ys) m = energy xs m + energy ys m := by
    simp [energy, RateDeviance.constant, List.sum_append]
  rw [scatter, append, merge_mean xs ys left right, recenter xs (Rat.ne_of_gt left),
    recenter ys (Rat.ne_of_gt right)]
  have := mean_cost (total xs) (total ys) (mean xs) (mean ys) (by grind)
  grind

-- In exact units selecting the heavier anchor cannot change either
-- moment. When a is the larger mass, a/(a+b) lies in [1/2, 1].
theorem swap_anchor (a b x y : Rat) (nz : a+b ≠ 0) :
    pooled a b x y = pooled b a y x ∧ between a b x y = between b a y x := by
  have ratio := Rat.mul_inv_cancel _ nz
  simp only [pooled, between, Rat.add_comm b a, Rat.div_def]
  constructor <;> grind

theorem heavy_share (a b : Rat) (light : 0 < b) (order : b ≤ a) :
    1 ≤ 2 * (a/(a+b)) ∧ a/(a+b) ≤ 1 := by
  have pos : 0 < a+b := by grind
  have ratio := Rat.div_mul_cancel (a := a) (Rat.ne_of_gt pos)
  constructor <;> apply Rat.le_of_mul_le_mul_right _ pos <;> grind

theorem coefficient_bounds (a b : Rat) (light : 0 < b) (order : b ≤ a) :
    let c := a * (b/(a+b))
    b ≤ 2*c ∧ c ≤ b := by
  obtain ⟨lo, hi⟩ := heavy_share a b light order
  have l := Rat.mul_le_mul_of_nonneg_left lo (Rat.le_of_lt light)
  have h := Rat.mul_le_mul_of_nonneg_left hi (Rat.le_of_lt light)
  simp only [Rat.div_def] at l h ⊢
  grind

theorem scaled_gap (x u y v unit : Rat) (nz : unit ≠ 0) :
    let d := (y/unit - x/unit) + (v/unit - u/unit)
    d * unit = (y+v) - (x+u) := by
  simp only [Rat.div_def]
  have := Rat.mul_inv_cancel _ nz
  grind

-- The two offset formulas differ only in whether the small mass is
-- multiplied into the gap before division. The squared unit cancels
-- the two inverse units even for a subnormal unscaled coefficient.
theorem scaled_merge (a b x y unit d : Rat) (gap : d * unit = y-x) :
    x + (b*unit/(a+b))*d = pooled a b x y ∧
    x + ((b*unit)*d)/(a+b) = pooled a b x y ∧
    (b*unit*unit)*(a/(a+b))*d*d = between a b x y := by
  simp only [pooled, between, Rat.div_def, ← gap]
  exact ⟨by grind, by grind, by grind⟩

theorem singleton (x a : Rat) (pos : 0 < a) :
    mean [(x,a)] = x ∧ scatter [(x,a)] = 0 := by
  have avg : mean [(x,a)] = x := by
    simpa [mean, numerator, total, Rat.add_zero] using
      (Rat.mul_div_cancel (a := x) (Rat.ne_of_gt pos))
  rw [scatter, avg]
  simp [energy, RateDeviance.constant, square, Rat.sub_self, Rat.add_zero]

theorem pair_scatter (x a y b : Rat) (left : 0 < a) (right : 0 < b) :
    scatter [(x,a), (y,b)] = between a b x y := by
  have h := merge_scatter [(x,a)] [(y,b)]
    (by simpa [total, Rat.add_zero]) (by simpa [total, Rat.add_zero])
  obtain ⟨mx, sx⟩ := singleton x a left
  obtain ⟨my, sy⟩ := singleton y b right
  simpa [mx, sx, my, sy, total, Rat.add_zero, Rat.zero_add] using h

-- Use force_finite on a nonempty scored column. R² additionally needs
-- at least two rows, independently of how many have positive mass.
def score (loss target : Rat) :=
  if target = 0 then (if loss = 0 then (1 : Rat) else 0) else 1 - loss / target

theorem forced_constant (truth errors : Rows) (valid : ∀ e ∈ errors, 0 ≤ e.2)
    (flat : scatter truth = 0) :
    score (energy errors 0) (scatter truth) = 1 ↔ ∀ e ∈ errors, e.2 ≠ 0 → e.1 = 0 := by
  rw [score, ite_eq_left flat]
  have := (energy_zero errors 0 valid).2
  split <;> grind

theorem score_order (u v target : Rat) (pos : 0 < target) :
    score u target < score v target ↔ v < u := by
  simp only [score, ite_eq_right (Rat.ne_of_gt pos)]
  have a := Rat.div_mul_cancel (a := u) (Rat.ne_of_gt pos)
  have b := Rat.div_mul_cancel (a := v) (Rat.ne_of_gt pos)
  have h := Rat.mul_lt_mul_right (a := v/target) (b := u/target) pos
  grind

private theorem energy_perm {xs ys : Rows} (p : xs.Perm ys) (m : Rat) :
    energy xs m = energy ys m := by
  rw [energy, energy, RateDeviance.constant, RateDeviance.constant, List.sum_eq_foldl,
    List.sum_eq_foldl]
  exact (p.map _).foldl_eq' (by intros; grind) _

theorem scatter_perm {xs ys : Rows} (p : xs.Perm ys) : scatter xs = scatter ys := by
  rw [scatter, scatter, order_invariant p, energy_perm p]

theorem r2_permutation {xs ys errors reordered : Rows} (p : xs.Perm ys)
    (q : errors.Perm reordered) :
    score (energy errors 0) (scatter xs) = score (energy reordered 0) (scatter ys) := by
  rw [scatter_perm p, energy_perm q]

-- Only the second row has a nonzero target and error. Its mass cancels
-- in the ratio even when it is arbitrarily small compared with the first.
theorem pair_scores (a b x d : Rat) (left : 0 < a) (right : 0 < b) (nz : x ≠ 0) :
    let target := scatter [(0,a), (x,b)]
    let errors : Rows := [(0,a), (d*x,b)]
    score (energy errors 0) target = 1 - d*d*((a+b)/a) ∧
    score (scatter errors) target = 1 - d*d := by
  have ab : a+b ≠ 0 := by grind
  have na := Rat.ne_of_gt left
  have nb := Rat.ne_of_gt right
  have ratio := Rat.div_mul_cancel (a := b) ab
  have n : between a b 0 x ≠ 0 := by
    have r : b/(a+b) ≠ 0 := fun e => nb ((zero_share b _ ab).mp e)
    simp [between, Rat.mul_eq_zero, r, na]
    grind
  have loss : energy [(0,a), (d*x,b)] 0 = d*d*((a+b)/a) * between a b 0 x := by
    have inv := Rat.mul_inv_cancel _ na
    simp only [energy, RateDeviance.constant, List.map_cons, List.map_nil, List.sum_cons,
      List.sum_nil, square, between, Rat.div_def] at ratio ⊢
    grind
  have centered : between a b 0 (d*x) = d*d * between a b 0 x := by
    unfold between
    grind
  simp only [pair_scatter _ _ _ _ left right, score, ite_eq_right n, loss, centered,
    Rat.mul_div_cancel n]
  exact ⟨trivial, trivial⟩

end RegressionScatter
