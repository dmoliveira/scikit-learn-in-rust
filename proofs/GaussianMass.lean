import FoldMeans

namespace GaussianMass

-- Model coordinates in matching columns. No assumption that either
-- the raw difference or the raw squared distance fits in a double.
abbrev Pair := Rat × Rat

def penalty (h : Rat) (row : List Pair) :=
  (row.map fun (x, y) => ((x-y)/h) * ((x-y)/h) / 2).sum

theorem separate_endpoints (x y h : Rat) : (x-y)/h = x/h - y/h := by
  simp only [Rat.div_def]
  grind

theorem half_square (row : List Pair) (h : Rat) :
    penalty h row = (row.map fun (x, y) => (x-y) * (x-y)).sum / 2 / h / h := by
  induction row with
  | nil => simp [penalty, Rat.div_def]
  | cons xy row ih =>
    unfold penalty at *
    simp only [List.map_cons, List.sum_cons, Rat.div_def] at ih ⊢
    grind

theorem bandwidth_units (row : List Pair) (h k : Rat) (nz : k ≠ 0) :
    penalty (h*k) (row.map fun (x, y) => (x*k, y*k)) = penalty h row := by
  rw [penalty, List.map_map, penalty]
  congr 1
  apply List.map_congr_left
  rintro ⟨x, y⟩ _
  have same : (x*k-y*k)/(h*k) = (x-y)/h := by
    rw [Rat.div_def, Rat.inv_mul_rev, Rat.div_def]
    have := Rat.mul_inv_cancel _ nz
    grind
  simp only [Function.comp_apply, same]

-- Work with nonnegative kernel masses in common units. The ratios of
-- two positive masses stand for exponentials of log differences. A
-- zero models a skipped -∞ term. Logs, exp and rounding are external.
structure Parts where
  high : Rat
  low : Rat

def Parts.value (p : Parts) := p.high + p.low

-- Allow arbitrary high products/sums. In this model *residuals* and
-- their accumulation are exact, including the multiply-add correction.
structure Policy where
  mul : Rat → Rat → Rat
  add : Rat → Rat → Rat

def shift (p : Policy) (s : Parts) (a : Rat) : Parts :=
  let high := p.mul s.high a
  ⟨high, s.low * a + (s.high * a - high)⟩

def insert (p : Policy) (s : Parts) (w : Rat) : Parts :=
  let high := p.add s.high w
  ⟨high, s.low + FoldMeans.residual s.high w high⟩

theorem shifted_parts (p : Policy) (s : Parts) (a : Rat) :
    (shift p s a).value = s.value * a := by
  simp only [shift, Parts.value]
  grind

theorem inserted_parts (p : Policy) (s : Parts) (w : Rat) :
    (insert p s w).value = s.value + w := by
  have := FoldMeans.residual_pair s.high w (p.add s.high w)
  simp only [insert, Parts.value]
  grind

structure State where
  peak : Rat
  parts : Parts

def State.mass (s : State) := s.parts.value * s.peak

def step (p : Policy) (s : State) (w : Rat) : State :=
  if w = 0 then s
  else if s.peak < w then
    ⟨w, insert p (shift p s.parts (s.peak / w)) 1⟩
  else ⟨s.peak, insert p s.parts (w / s.peak)⟩

theorem new_peak (p : Policy) (s : State) {w : Rat} (positive : 0 < w)
    (larger : s.peak < w) :
    (step p s w).peak = w ∧
      (step p s w).parts.value = s.parts.value * (s.peak / w) + 1 ∧
      (step p s w).mass = s.mass + w := by
  have nz := Rat.ne_of_gt positive
  simp only [step, nz, ↓reduceIte, larger, State.mass, inserted_parts, shifted_parts]
  rw [Rat.add_mul, Rat.mul_assoc, Rat.div_mul_cancel nz, Rat.one_mul]
  simp

theorem lower_or_equal (p : Policy) (s : State) {w : Rat} (positive : 0 < w)
    (below : w ≤ s.peak) :
    (step p s w).peak = s.peak ∧
      (step p s w).parts.value = s.parts.value + w / s.peak ∧
      (step p s w).mass = s.mass + w := by
  have nz := Rat.ne_of_gt (show 0 < s.peak by grind)
  simp only [step, Rat.ne_of_gt positive, Rat.not_lt.mpr below, ↓reduceIte, State.mass,
    inserted_parts, Rat.add_mul, Rat.div_mul_cancel nz]
  simp

def empty : State := ⟨0, ⟨0, 0⟩⟩
def run (p : Policy) (ws : List Rat) := ws.foldl (step p) empty
def Valid (ws : List Rat) := ∀ w ∈ ws, 0 ≤ w

-- Characterize the final maximum by all its upper bounds. This also
-- specifies the initial sentinel and any number of leading zero terms.
theorem scan (p : Policy) (s : State) (start : 0 ≤ s.peak) {ws : List Rat} (valid : Valid ws) :
    let t := ws.foldl (step p) s
    t.mass = s.mass + ws.sum ∧
      ∀ b, t.peak ≤ b ↔ s.peak ≤ b ∧ ∀ w ∈ ws, w ≤ b := by
  induction ws generalizing s with
  | nil => simp [Rat.add_zero]
  | cons w ws ih =>
    have hw := valid w List.mem_cons_self
    have ok : 0 ≤ (step p s w).peak := by
      unfold step
      split
      · exact start
      · split <;> assumption
    obtain ⟨mass, peak⟩ := ih (step p s w) ok fun v hv => valid v (List.mem_cons_of_mem _ hv)
    have rule : (step p s w).mass = s.mass + w ∧
        ∀ b, (step p s w).peak ≤ b ↔ s.peak ≤ b ∧ w ≤ b := by
      by_cases zero : w = 0
      · subst w
        simp [step, Rat.add_zero]
        grind
      have pos : 0 < w := by grind
      by_cases lt : s.peak < w
      · obtain ⟨a, _, c⟩ := new_peak p s pos lt
        exact ⟨c, by rw [a]; grind⟩
      · obtain ⟨a, _, c⟩ := lower_or_equal p s pos (Rat.not_lt.mp lt)
        exact ⟨c, by rw [a]; grind⟩
    simp only [List.foldl_cons, List.sum_cons, mass, rule.1, peak, rule.2, List.forall_mem_cons,
      Rat.add_assoc, and_assoc, true_and]
    simp

theorem running_mass (p : Policy) {ws : List Rat} (valid : Valid ws) :
    (run p ws).mass = ws.sum := by
  simpa [run, empty, State.mass, Rat.zero_add] using (scan p empty Rat.le_refl valid).1

theorem peak_bound (p : Policy) {ws : List Rat} (valid : Valid ws) (b : Rat) :
    (run p ws).peak ≤ b ↔ 0 ≤ b ∧ ∀ w ∈ ws, w ≤ b :=
  (scan p empty Rat.le_refl valid).2 b

theorem peak_positive (p : Policy) {ws : List Rat} (valid : Valid ws) :
    0 < (run p ws).peak ↔ ∃ w ∈ ws, 0 < w := by
  have := peak_bound p valid 0
  grind

private theorem sum_bounds {ws : List Rat} (valid : Valid ws) {b : Rat}
    (bound : ∀ w ∈ ws, w ≤ b) :
    0 ≤ ws.sum ∧ (∀ w ∈ ws, w ≤ ws.sum) ∧ ws.sum ≤ ws.length * b := by
  induction ws with
  | nil => simp
  | cons w ws ih =>
    obtain ⟨nonneg, member, total⟩ := ih
      (fun v hv => valid v (List.mem_cons_of_mem _ hv))
      (fun v hv => bound v (List.mem_cons_of_mem _ hv))
    have := valid w List.mem_cons_self
    have := bound w List.mem_cons_self
    rw [List.sum_cons, List.length_cons, Rat.natCast_add, Rat.add_mul, List.forall_mem_cons]
    simp [Rat.one_mul]
    grind

-- When there is a finite peak its shifted weight is one, and no
-- other row can exceed it. The exact log argument is in [1,n].
theorem shifted_bounds (p : Policy) {ws : List Rat} (valid : Valid ws)
    (someWeight : ∃ w ∈ ws, 0 < w) :
    1 ≤ (run p ws).parts.value ∧ (run p ws).parts.value ≤ ws.length := by
  let s := run p ws
  have pos : 0 < s.peak := (peak_positive p valid).mpr someWeight
  have all := ((peak_bound p valid s.peak).mp Rat.le_refl).2
  obtain ⟨nonneg, member, total⟩ := sum_bounds valid all
  have lower : s.peak ≤ ws.sum := (peak_bound p valid _).mpr ⟨nonneg, member⟩
  have mass : s.parts.value * s.peak = ws.sum := running_mass p valid
  change 1 ≤ s.parts.value ∧ s.parts.value ≤ ws.length
  constructor
  · apply Rat.not_lt.mp
    intro bad
    have := Rat.mul_lt_mul_of_pos_right bad pos
    grind
  · apply Rat.not_lt.mp
    intro bad
    have := Rat.mul_lt_mul_of_pos_right bad pos
    grind

def average (p : Policy) (ws : List Rat) := (run p ws).mass / ws.length

theorem direct_average (p : Policy) {ws : List Rat} (valid : Valid ws) :
    average p ws = ws.sum / ws.length := by rw [average, running_mass p valid]

theorem peak_order (p q : Policy) {xs ys : List Rat} (valid : Valid xs) (perm : xs.Perm ys) :
    (run p xs).peak = (run q ys).peak ∧ average p xs = average q ys := by
  have good : Valid ys := fun w hw => valid w (perm.mem_iff.mpr hw)
  have upper (b : Rat) : (run p xs).peak ≤ b ↔ (run q ys).peak ≤ b := by
    simp only [peak_bound p valid, peak_bound q good, perm.mem_iff]
  have same : xs.sum = ys.sum := by
    rw [List.sum_eq_foldl, List.sum_eq_foldl]
    exact perm.foldl_eq' (by intros; grind) _
  refine ⟨Rat.le_antisymm ((upper _).mpr Rat.le_refl) ((upper _).mp Rat.le_refl), ?_⟩
  rw [direct_average p valid, direct_average q good, same, perm.length_eq]

theorem skipped_row (p : Policy) (xs ys : List Rat) :
    run p (xs ++ 0 :: ys) = run p (xs ++ ys) ∧
      average p (xs ++ 0 :: ys) = (run p (xs ++ ys)).mass / ((xs ++ ys).length + 1 : Nat) := by
  simp [run, average, List.foldl_append, show ∀ s, step p s 0 = s by simp [step], Nat.add_assoc]

private theorem copies (ws : List Rat) (k : Nat) (valid : Valid ws) :
    let rows := (List.replicate k ws).flatten
    Valid rows ∧ rows.length = ws.length * k ∧ rows.sum = ws.sum * k := by
  induction k with
  | zero => simp [Valid]
  | succ k ih =>
    obtain ⟨ok, len, sum⟩ := ih
    simp only [List.replicate_succ, List.flatten_cons, List.length_append, List.sum_append,
      len, sum, Nat.mul_succ, Rat.natCast_add, Rat.mul_add]
    refine ⟨?_, by omega, by simp [Rat.mul_one, Rat.add_comm]⟩
    intro w hw
    exact (List.mem_append.mp hw).elim (valid w) (ok w)

theorem replicated (p : Policy) {ws : List Rat} (valid : Valid ws) {k : Nat} (positive : 0 < k) :
    average p (List.replicate k ws).flatten = average p ws := by
  obtain ⟨ok, len, sum⟩ := copies ws k valid
  rw [direct_average p ok, direct_average p valid, len, sum, Rat.natCast_mul, Rat.div_def,
    Rat.inv_mul_rev, ← Rat.mul_assoc, Rat.mul_assoc ws.sum,
    Rat.mul_inv_cancel _ (Rat.ne_of_gt (Rat.natCast_pos.mpr positive)), Rat.mul_one, Rat.div_def]

end GaussianMass
