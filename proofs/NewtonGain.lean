import Std

namespace NewtonGain

-- Histogram split search in exact arithmetic. The two sets of rows
-- already have gradient and Hessian sums. The tree stores the negative
-- of each ratio, multiplied by the learning rate.
structure Stats where
  g : Rat
  h : Rat

def merge (l r : Stats) : Stats := ⟨l.g + r.g, l.h + r.h⟩
def denom (s : Stats) (p : Rat) := s.h + p
def ratio (s : Stats) (p : Rat) := s.g / denom s p
def score (s : Stats) (p : Rat) := ratio s p * s.g
def cost (s : Stats) (p v : Rat) := 2 * s.g * v + denom s p * v * v

variable {l r s : Stats} {p : Rat}

private theorem square (x : Rat) : 0 ≤ x * x := by
  cases Rat.le_total (a := 0) (b := x) with
  | inl h => exact Rat.mul_nonneg h h
  | inr h =>
    have nn : 0 ≤ -x := by grind
    have := Rat.mul_nonneg nn nn
    grind

private theorem cancel (h : 0 < denom s p) : ratio s p * denom s p = s.g :=
  Rat.div_mul_cancel (Rat.ne_of_gt h)

-- The score is twice the optimal reduction of the local quadratic,
-- before shrinkage. Characterize equality for any proposed leaf value.
theorem leaf_minimum (h : 0 < denom s p) (v : Rat) :
    -score s p ≤ cost s p v ∧ (cost s p v = -score s p ↔ v = -ratio s p) := by
  have eq := cancel h
  have gap : cost s p v + score s p =
      denom s p * ((v + ratio s p) * (v + ratio s p)) := by
    unfold cost score
    grind
  have nn := Rat.mul_nonneg (Rat.le_of_lt h) (square (v + ratio s p))
  have zero := Rat.mul_eq_zero (a := denom s p) (b := (v + ratio s p) * (v + ratio s p))
  have sq := Rat.mul_eq_zero (a := v + ratio s p) (b := v + ratio s p)
  grind

theorem shrunk_leaf (h : 0 < denom s p) (rate : Rat) :
    cost s p (-ratio s p * rate) = -(rate * (2 - rate)) * score s p := by
  have := cancel h
  unfold cost score
  grind

-- The ratio involving the larger child is in [1/2, 1]. In particular
-- even a tiny child can contribute, independently of its sibling's size.
def scale (a b d : Rat) := min a b * (max a b / d)

theorem scale_bounds (hl : 0 < l.h) (hr : 0 < r.h) (penalty : 0 ≤ p) :
    let a := denom l p
    let b := denom r p
    let d := denom (merge l r) p
    0 < scale a b d ∧ scale a b d ≤ min a b ∧ min a b ≤ 2 * scale a b d := by
  intro a b d
  have pos : 0 < d := by unfold d denom merge; grind
  have bounds : 0 < min a b ∧ max a b ≤ d ∧ d ≤ max a b + max a b := by
    simp only [a, b, d, denom, merge, Rat.min_def, Rat.max_def]
    split <;> grind
  obtain ⟨sm, upper, lower⟩ := bounds
  have inv := Rat.le_of_lt (Rat.inv_pos.mpr pos)
  have one := Rat.mul_inv_cancel _ (Rat.ne_of_gt pos)
  have hi := Rat.mul_le_mul_of_nonneg_right upper inv
  have lo := Rat.mul_le_mul_of_nonneg_right lower inv
  have := Rat.mul_le_mul_of_nonneg_left hi (Rat.le_of_lt sm)
  have := Rat.mul_le_mul_of_nonneg_left lo (Rat.le_of_lt sm)
  rw [scale, Rat.div_def]
  grind

-- The parent pays the penalty once. d = a+b-p, not a+b.
def gain (l r : Stats) (p : Rat) :=
  let a := denom l p
  let b := denom r p
  let d := denom (merge l r) p
  let u := ratio l p
  let v := ratio r p
  let spread := scale a b d * (u - v) * (u - v)
  if p = 0 then spread else spread - (p * (a / d) * u * u + p * (b / d) * v * v)

private theorem scale_product (a b d : Rat) : scale a b d = a * b * d⁻¹ := by
  simp only [scale, Rat.min_def, Rat.max_def, Rat.div_def]
  split <;> grind

private theorem parent (hl : 0 < l.h) (hr : 0 < r.h) (penalty : 0 ≤ p) :
    0 < denom l p ∧ 0 < denom r p ∧ 0 < denom (merge l r) p := by
  simp only [denom, merge]
  grind

theorem gap_gain (hl : 0 < l.h) (hr : 0 < r.h) (penalty : 0 ≤ p) :
    gain l r p = score l p + score r p - score (merge l r) p := by
  obtain ⟨left, right, both⟩ := parent hl hr penalty
  have a := cancel left
  have b := cancel right
  have d := Rat.mul_inv_cancel _ (Rat.ne_of_gt both)
  have sum : denom (merge l r) p = denom l p + denom r p - p := by
    simp only [denom, merge]
    grind
  have base : score (merge l r) p = (l.g + r.g) * (denom (merge l r) p)⁻¹ * (l.g + r.g) := by
    rw [score, ratio, Rat.div_def]; rfl
  rw [base, score, score]
  simp only [gain, scale_product, Rat.div_def]
  split <;> grind

theorem symmetric_gain (hl : 0 < l.h) (hr : 0 < r.h) (penalty : 0 ≤ p) :
    gain l r p = gain r l p := by
  have eq : merge l r = merge r l := by simp only [merge, Rat.add_comm]
  rw [gap_gain hl hr penalty, gap_gain hr hl penalty, eq, Rat.add_comm]

-- The proof concerns the quadratic proxy, not the subsequent log loss.
-- Signed gain is meaningful even for a proposed cut that gets rejected.
theorem split_reduction (hl : 0 < l.h) (hr : 0 < r.h) (penalty : 0 ≤ p) (rate : Rat) :
    let fit := fun s => cost s p (-ratio s p * rate)
    fit (merge l r) - (fit l + fit r) = rate * (2 - rate) * gain l r p := by
  obtain ⟨left, right, both⟩ := parent hl hr penalty
  simp only [shrunk_leaf left, shrunk_leaf right, shrunk_leaf both, gap_gain hl hr penalty]
  grind

theorem unpenalized_split (hl : 0 < l.h) (hr : 0 < r.h) :
    0 ≤ gain l r 0 ∧ (0 < gain l r 0 ↔ ratio l 0 ≠ ratio r 0) := by
  have pos := (scale_bounds hl hr (p := 0) Rat.le_refl).1
  let diff := ratio l 0 - ratio r 0
  have nn := Rat.mul_nonneg (Rat.le_of_lt pos) (square diff)
  simp only [gain, ↓reduceIte, Rat.mul_assoc]
  have eq := Rat.mul_eq_zero (a := diff) (b := diff)
  have zero := Rat.mul_eq_zero (a := scale (denom l 0) (denom r 0) (denom (merge l r) 0))
    (b := diff * diff)
  grind

-- A common change of the initial prediction adds h * delta to each
-- squared-error gradient sum. Without a penalty the gain cannot change.
def shift (s : Stats) (delta : Rat) : Stats := ⟨s.g + s.h * delta, s.h⟩

theorem initial_shift (hl : 0 < l.h) (hr : 0 < r.h) (delta : Rat) :
    gain (shift l delta) (shift r delta) 0 = gain l r 0 := by
  have add (s : Stats) (h : 0 < s.h) : ratio (shift s delta) 0 = ratio s 0 + delta := by
    have := Rat.mul_inv_cancel _ (Rat.ne_of_gt h)
    simp only [ratio, denom, shift, Rat.add_zero, Rat.div_def]
    grind
  have gap : ratio (shift l delta) 0 - ratio (shift r delta) 0 = ratio l 0 - ratio r 0 := by
    rw [add _ hl, add _ hr]
    grind
  simp only [gain, gap, ↓reduceIte]
  rfl

-- Clear only positive denominators to check the sign independently
-- of either floating-point evaluation order.
def volume (l r : Stats) (p : Rat) :=
  denom l p * denom r p * denom (merge l r) p

theorem cleared_gain (hl : 0 < l.h) (hr : 0 < r.h) (penalty : 0 ≤ p) :
    let a := denom l p
    let b := denom r p
    let d := denom (merge l r) p
    0 < volume l r p ∧ gain l r p * volume l r p =
      d * (b * l.g * l.g + a * r.g * r.g) - a * b * (l.g + r.g) * (l.g + r.g) := by
  obtain ⟨left, right, both⟩ := parent hl hr penalty
  have a := cancel left
  have b := cancel right
  have c := cancel both
  have eq : (merge l r).g = l.g + r.g := rfl
  refine ⟨Rat.mul_pos (Rat.mul_pos left right) both, ?_⟩
  rw [gap_gain hl hr penalty]
  unfold volume score
  grind

-- Why the fitted starting value matters. The three targets are
-- [3/4, 1, 2], with weights [1, m, m] and penalty 1/8. Consider the
-- second split, between the first two rows. The exact mean tends to
-- 3/2, but substituting that limit *reverses* the split decision.
def light (z : Rat) : Stats := ⟨z - 3 / 4, 1⟩
def heavy (z m : Rat) : Stats := ⟨m * (z - 1), m⟩

theorem penalty_reversal (m : Rat) (pos : 0 < m) :
    let mean := (3 / 4 + 3 * m) / (1 + 2 * m)
    0 < gain (light mean) (heavy mean m) (1 / 8) ∧
    gain (light (3 / 2)) (heavy (3 / 2) m) (1 / 8) < 0 := by
  intro mean
  have checked (z : Rat) := cleared_gain (l := light z) (r := heavy z m) (p := 1 / 8)
    (by change (0 : Rat) < 1; decide) pos (by rw [Rat.div_def]; grind)
  obtain ⟨v, eq⟩ := checked mean
  obtain ⟨w, rev⟩ := checked (3 / 2)
  have d : 0 < 1 + 2 * m := by grind
  have atMean : mean * (1 + 2 * m) = 3 / 4 + 3 * m := Rat.div_mul_cancel (Rat.ne_of_gt d)
  have high : gain (light mean) (heavy mean m) (1 / 8) *
      volume (light mean) (heavy mean m) (1 / 8) * 256 * (1 + 2 * m) * (1 + 2 * m) =
      9 * m * m * (4 * m + 5) := by
    rw [eq]
    simp only [light, heavy, denom, merge, Rat.div_def] at atMean ⊢
    grind
  have low : gain (light (3 / 2)) (heavy (3 / 2) m) (1 / 8) *
      volume (light (3 / 2)) (heavy (3 / 2) m) (1 / 8) * 256 = -9 * m := by
    rw [rev]
    simp only [light, heavy, denom, merge, Rat.div_def]
    grind
  constructor
  · have positive := Rat.mul_pos (Rat.mul_pos pos pos) (by grind : 0 < 4 * m + 5)
    apply Rat.not_le.mp
    intro refused
    have nonpos := Rat.mul_le_mul_of_nonneg_right refused
      (Rat.le_of_lt (Rat.mul_pos (Rat.mul_pos v d) d))
    grind
  · apply Rat.not_le.mp
    intro accepted
    have nonneg := Rat.mul_nonneg accepted (Rat.le_of_lt w)
    grind

end NewtonGain
