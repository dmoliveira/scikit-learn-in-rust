import PathWinners

namespace FoldMeans

-- Model the high parts as arbitrary approximations. The residuals, their
-- accumulation, changes of units and final correction use exact rationals.
-- In particular this does not assert that an f64 low part is always exact.
structure Total where
  high : Rat
  low : Rat
  scale : Rat

def zero : Total := ⟨0, 0, 1⟩

def Tracks (t : Total) (value : Rat) :=
  0 < t.scale ∧ t.high + t.low = value * t.scale

def residual (a b high : Rat) :=
  if b.abs ≤ a.abs then (a - high) + b else (b - high) + a

theorem residual_pair (a b high : Rat) : high + residual a b high = a + b := by
  unfold residual
  split <;> grind

def resize (t : Total) (smaller : Bool) : Total :=
  if smaller then ⟨t.high / 2, t.low / 2, t.scale / 2⟩ else t

variable {t : Total} {value : Rat}

theorem power_shift (h : Tracks t value) (smaller : Bool) :
    Tracks (resize t smaller) value := by
  cases smaller
  · exact h
  · obtain ⟨pos, eq⟩ := h
    simp only [resize, ↓reduceIte, Tracks, Rat.div_def]
    exact ⟨Rat.mul_pos pos (Rat.inv_pos.mpr (by decide)), by grind⟩

-- An overflow decision can depend on the entire current state and input.
-- The next term must use the same new units as BOTH parts of the prefix.
structure Policy where
  smaller : Total → Rat → Bool
  approx : Rat → Rat → Rat

def add (p : Policy) (t : Total) (x : Rat) : Total :=
  let s := resize t (p.smaller t x)
  let term := x * s.scale
  let high := p.approx s.high term
  ⟨high, s.low + residual s.high term high, s.scale⟩

theorem compensated_step (p : Policy) (h : Tracks t value) (x : Rat) :
    Tracks (add p t x) (value + x) := by
  let s := resize t (p.smaller t x)
  have hs : Tracks s value := power_shift h _
  let high := p.approx s.high (x * s.scale)
  refine ⟨hs.1, ?_⟩
  change high + (s.low + residual s.high (x * s.scale) high) = (value + x) * s.scale
  have := residual_pair s.high (x * s.scale) high
  have := hs.2
  grind

theorem stream_total (p : Policy) (xs : List Rat) (h : Tracks t value) :
    Tracks (xs.foldl (add p) t) (value + xs.sum) := by
  induction xs generalizing t value with
  | nil => simpa [Rat.add_zero] using h
  | cons x xs ih =>
    rw [List.foldl_cons, List.sum_cons, ← Rat.add_assoc]
    exact ih (compensated_step p h x)

-- Division can have a residual even when the high sum is exact. Correct
-- the proposed quotient q with the division residual AND the low sum.
def finish (s : Total) (n : Rat) (high q : Rat) :=
  let low := residual s.high s.low high
  (q + ((-q * n + high) + low) / n) / s.scale

theorem corrected_quotient (h : Tracks t value) {n : Rat} (hn : 0 < n) (high q : Rat) :
    finish t n high q = value / n := by
  have count := Rat.mul_inv_cancel _ (Rat.ne_of_gt hn)
  have scale := Rat.mul_inv_cancel _ (Rat.ne_of_gt h.1)
  have := (residual_pair t.high t.low high).trans h.2
  simp only [finish, Rat.div_def]
  grind

def mean (xs : List Rat) := xs.sum / xs.length

-- The combination of the two final parts can itself require halving.
-- The divisor can be fractional, e.g. a scaled mass times an output count.
theorem scaled_mass (p : Policy) (xs : List Rat) {n : Rat} (hn : 0 < n)
    (smaller : Bool) (high q : Rat) :
    finish (resize (xs.foldl (add p) zero) smaller) n high q = xs.sum / n := by
  have h : Tracks zero 0 := ⟨by decide, by simp [zero, Rat.add_zero]⟩
  have full := stream_total p xs h
  rw [Rat.zero_add] at full
  exact corrected_quotient (power_shift full _) hn high q

-- Keep the count explicit: a zero term may be skipped by the caller.
theorem scaled_fold (p : Policy) (xs : List Rat) {n : Nat} (hn : 0 < n)
    (smaller : Bool) (high q : Rat) :
    finish (resize (xs.foldl (add p) zero) smaller) n high q = xs.sum / n :=
  scaled_mass p xs (Rat.natCast_pos.mpr hn) smaller high q

-- In exact arithmetic, one common nonzero denominator preserves both
-- strict order and ties. The compared totals can have either sign.
theorem mean_comparison (xs ys : List Rat) (size : xs.length = ys.length)
    (nonempty : 0 < ys.length) :
    (mean xs < mean ys ↔ xs.sum < ys.sum) ∧ (mean xs = mean ys ↔ xs.sum = ys.sum) := by
  have pos := Rat.natCast_pos.mpr nonempty
  have nz := Rat.ne_of_gt pos
  unfold mean
  rw [size]
  constructor
  · constructor
    · intro h
      simpa only [Rat.div_mul_cancel nz] using Rat.mul_lt_mul_of_pos_right h pos
    · intro h
      simp only [Rat.div_def]
      exact Rat.mul_lt_mul_of_pos_right h (Rat.inv_pos.mpr pos)
  · constructor
    · intro h
      simpa only [Rat.div_mul_cancel nz] using congrArg (· * (ys.length : Rat)) h
    · exact fun h => by rw [h]

-- Select by maximization (negate losses for minimization). Equality of
-- the complete scans includes the identity of the first tied position.
def scan {A : Type} (score : A → Rat) (first : A) (rest : List A) :=
  rest.foldl (fun best x => if score best < score x then x else best) first

theorem equal_count_winner {A : Type} (scores : A → List Rat) {n : Nat} (hn : 0 < n)
    (first : A) (rest : List A) (shape : ∀ a ∈ first :: rest, (scores a).length = n) :
    scan (fun a => mean (scores a)) first rest =
      scan (fun a => (scores a).sum) first rest := by
  induction rest generalizing first with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.forall_mem_cons] at shape
    obtain ⟨hf, hx, tail⟩ := shape
    have eq := (mean_comparison (scores first) (scores x) (hf.trans hx.symm) (hx ▸ hn)).1
    unfold scan
    simp only [List.foldl_cons, eq]
    split
    · exact ih x (List.forall_mem_cons.mpr ⟨hx, tail⟩)
    · exact ih first (List.forall_mem_cons.mpr ⟨hf, tail⟩)

theorem mean_interval (xs : List Rat) (lo hi : Rat) (nonempty : 0 < xs.length)
    (bounds : ∀ x ∈ xs, lo ≤ x ∧ x ≤ hi) : lo ≤ mean xs ∧ mean xs ≤ hi := by
  have total : lo * xs.length ≤ xs.sum ∧ xs.sum ≤ hi * xs.length := by
    clear nonempty
    induction xs with
    | nil => simp
    | cons x xs ih =>
      obtain ⟨head, tail⟩ := List.forall_mem_cons.mp bounds
      have := ih tail
      rw [List.length_cons, Rat.natCast_add, List.sum_cons]
      simp only [Rat.natCast_ofNat]
      grind
  have pos := Rat.natCast_pos.mpr nonempty
  unfold mean
  constructor <;> apply Rat.le_of_mul_le_mul_right _ pos <;>
    rw [Rat.div_mul_cancel (Rat.ne_of_gt pos)]
  · exact total.1
  · exact total.2

theorem repeated_mean (x : Rat) {n : Nat} (hn : 0 < n) :
    mean (List.replicate n x) = x := by
  have := mean_interval (List.replicate n x) x x (by simpa) (by simp)
  exact Rat.le_antisymm this.2 this.1

open PathWinners

-- A payload is any one field of a fold winner (penalty, mixing ratio,
-- slope or intercept). Different folds can have different score tables.
abbrev Fold := Score × (Cell → Rat)

def field (first : Cell) (rest : List Cell) (f : Fold) :=
  (rest.foldl (save f.1 f.2) (first, f.2 first)).2

theorem winner_average (p : Policy) {n m : Nat} (hn : 0 < n) (hm : 0 < m)
    {first : Cell} {rest : List Cell} (order : paths n m = first :: rest)
    (folds : List Fold) (nonempty : 0 < folds.length) (smaller : Bool) (high q : Rat) :
    let total := folds.foldl (fun t f => add p t (field first rest f)) zero
    finish (resize total smaller) folds.length high q =
      mean (folds.map fun f => f.2 (strict f.1 n m)) := by
  have perm := path_permutation n m
  rw [order] at perm
  have valid (f : Fold) : field first rest f = f.2 (strict f.1 n m) := by
    rw [field, fold_payload, same_winner _ hn hm perm]
  simpa only [List.foldl_map, mean, List.length_map, valid] using
    scaled_fold p (folds.map fun f => f.2 (strict f.1 n m)) nonempty smaller high q

end FoldMeans
