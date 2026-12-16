import Voting

namespace Normalization

-- One query in class order. Only columns below k are read. Rationals
-- describe the supplied curve values, not how the solver obtained them.
abbrev Row := Nat → Rat
def mass (k : Nat) (x : Row) := ((List.range k).map x).sum
def Nonnegative (k : Nat) (x : Row) := ∀ i < k, 0 ≤ x i
def Distribution (k : Nat) (x : Row) := Nonnegative k x ∧ mass k x = 1

variable {k : Nat} {x : Row}

private theorem sum_bounds {xs : List Rat} (h : ∀ r ∈ xs, 0 ≤ r) :
    0 ≤ xs.sum ∧ ∀ r ∈ xs, r ≤ xs.sum := by
  induction xs with
  | nil => simp
  | cons a xs ih =>
    obtain ⟨rest, le⟩ := ih fun r hr => h r (List.mem_cons_of_mem _ hr)
    have first := h a List.mem_cons_self
    rw [List.sum_cons]
    refine ⟨Rat.add_nonneg first rest, ?_⟩
    intro r hr
    rcases List.mem_cons.mp hr with rfl | hr
    · grind
    · have := le r hr
      grind

theorem mass_bounds (h : Nonnegative k x) :
    0 ≤ mass k x ∧ ∀ i < k, x i ≤ mass k x := by
  have bounds := sum_bounds (xs := (List.range k).map x) (by
    intro r hr
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hr
    exact h i (List.mem_range.mp hi))
  exact ⟨bounds.1, fun i hi => bounds.2 _ (List.mem_map.mpr ⟨i, List.mem_range.mpr hi, rfl⟩)⟩

theorem probability_bounds (h : Distribution k x) (i : Nat) (hi : i < k) :
    0 ≤ x i ∧ x i ≤ 1 :=
  ⟨h.1 i hi, h.2 ▸ (mass_bounds h.1).2 i hi⟩

private theorem repeated (n : Nat) (p : Rat) :
    (List.replicate n p).sum = (n : Rat) * p := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.replicate_succ, List.sum_cons, ih, Rat.natCast_add, Rat.add_mul, Rat.add_comm]
    simp [Rat.one_mul]

private theorem zero_sum {xs : List Rat} (h : ∀ r ∈ xs, 0 ≤ r) :
    xs.sum = 0 ↔ ∀ r ∈ xs, r = 0 := by
  constructor
  · intro eq r hr
    exact Rat.le_antisymm (eq ▸ (sum_bounds h).2 _ hr) (h _ hr)
  · intro all
    have : xs = List.replicate xs.length (0 : Rat) := by
      rw [← List.map_const' (l := xs)]
      exact (List.map_id xs).symm.trans (List.map_congr_left all)
    rw [this, repeated, Rat.mul_zero]

-- Even a single nonzero column prevents the fallback. Missing validation
-- classes do not change the width of the row.
theorem zero_mass (h : Nonnegative k x) :
    mass k x = 0 ↔ ∀ i < k, x i = 0 := by
  rw [mass, zero_sum (by simpa [Nonnegative] using h)]
  simp

theorem positive_mass (h : Nonnegative k x) :
    0 < mass k x ↔ ∃ i < k, 0 < x i := by
  constructor
  · intro pos
    apply Classical.byContradiction
    intro empty
    apply Rat.ne_of_gt pos
    apply (zero_mass h).mpr
    intro i hi
    exact Rat.le_antisymm (Rat.not_lt.mp fun gt => empty ⟨i, hi, gt⟩) (h i hi)
  · rintro ⟨i, hi, pos⟩
    have := (mass_bounds h).2 i hi
    grind

def share (k : Nat) (x : Row) : Row := fun i => x i / mass k x
def normalize (k : Nat) (x : Row) : Row :=
  if mass k x = 0 then fun _ => 1 / (k : Rat) else share k x

private theorem scaled_sum (ids : List Nat) (x : Row) (a : Rat) :
    (ids.map fun i => x i * a).sum = (ids.map x).sum * a := by
  induction ids with
  | nil => simp
  | cons i ids ih => simp only [List.map_cons, List.sum_cons, ih, Rat.add_mul]

theorem scaled_mass (x : Row) (k : Nat) (a : Rat) :
    mass k (fun j => x j * a) = mass k x * a :=
  scaled_sum (List.range k) x a

theorem positive_row (h : Nonnegative k x) (pos : 0 < mass k x) :
    Distribution k (share k x) ∧
      ∀ i, share k x i * mass k x = x i ∧ (share k x i = 0 ↔ x i = 0) := by
  have nz := Rat.ne_of_gt pos
  have inv := Rat.inv_pos.mpr pos
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · intro i hi
    rw [share, Rat.div_def]
    exact Rat.mul_nonneg (h i hi) (Rat.le_of_lt inv)
  · unfold share
    rw [mass]
    simp only [Rat.div_def, scaled_sum]
    exact Rat.mul_inv_cancel _ nz
  · intro i
    refine ⟨Rat.div_mul_cancel nz, ?_⟩
    simp [share, Rat.div_def, Rat.mul_eq_zero, Rat.ne_of_gt inv]

-- In particular an empty document with only a symmetric positive prior
-- has equal topic proportions, independent of the size of the prior.
theorem constant_row (width : 0 < k) (p : Rat) (pos : 0 < p) :
    share k (fun _ => p) = fun _ => 1 / (k : Rat) := by
  funext i
  have n := Rat.natCast_pos.mpr width
  have nz := Rat.ne_of_gt (Rat.mul_pos n pos)
  rw [share, mass, List.map_const', List.length_range, repeated,
    ← Rat.mul_div_cancel (a := 1 / (k : Rat)) nz,
    ← Rat.mul_assoc, Rat.div_mul_cancel (Rat.ne_of_gt n), Rat.one_mul]

-- Calibration and SGD normalize independent estimates. A zero row is
-- replaced by exactly 1/k per class, never by 1/(number observed).
theorem uniform_fallback (width : 0 < k) (h : Nonnegative k x) :
    Distribution k (normalize k x) ∧
      (mass k x = 0 → ∀ i, normalize k x i = 1 / (k : Rat)) := by
  by_cases empty : mass k x = 0
  · have pos := Rat.natCast_pos.mpr width
    rw [normalize, ite_eq_left empty]
    refine ⟨⟨fun i _ => ?_, ?_⟩, fun _ _ => rfl⟩
    · rw [Rat.div_def, Rat.one_mul]
      exact Rat.le_of_lt (Rat.inv_pos.mpr pos)
    · rw [mass, List.map_const', List.length_range, repeated, Rat.div_def, Rat.one_mul,
        Rat.mul_inv_cancel _ (Rat.ne_of_gt pos)]
  · have pos := Rat.lt_of_le_of_ne (mass_bounds h).1 (Ne.symm empty)
    rw [normalize, ite_eq_right empty]
    exact ⟨(positive_row h pos).1, fun eq => (empty eq).elim⟩

theorem normalized_zero (width : 0 < k) (h : Nonnegative k x) (i : Nat) :
    normalize k x i = 0 ↔ mass k x ≠ 0 ∧ x i = 0 := by
  by_cases empty : mass k x = 0
  · have inv := Rat.inv_pos.mpr (Rat.natCast_pos.mpr width)
    simp [normalize, empty, Rat.div_def, Rat.one_mul, Rat.ne_of_gt inv]
  · have pos := Rat.lt_of_le_of_ne (mass_bounds h).1 (Ne.symm empty)
    rw [normalize, ite_eq_right empty, ((positive_row h pos).2 i).2, and_iff_right empty]

-- Other estimators use the same division but different zero policies.
-- On the training graph and in multiclass OvR an unreachable row stays
-- zero; a GP prediction requires a positive total instead.
def keepZero (k : Nat) (x : Row) := if 0 < mass k x then share k x else x
def requireMass (k : Nat) (x : Row) := if 0 < mass k x then some (share k x) else none

theorem keep_zero (h : Nonnegative k x) :
    (Distribution k (keepZero k x) ↔ ∃ i < k, 0 < x i) ∧
    (∀ i < k, keepZero k x i = 0 ↔ x i = 0) := by
  rw [← positive_mass h, keepZero]
  split
  next pos =>
    obtain ⟨dist, values⟩ := positive_row h pos
    exact ⟨iff_of_true dist pos, fun i _ => (values i).2⟩
  next zero =>
    have eq := Rat.le_antisymm (Rat.not_lt.mp zero) (mass_bounds h).1
    simp [Distribution, eq]

theorem require_mass (h : Nonnegative k x) :
    (requireMass k x = none ↔ ∀ i < k, x i = 0) ∧
    ∀ y, requireMass k x = some y → Distribution k y := by
  rw [← zero_mass h, requireMass]
  split
  next pos => simp [Rat.ne_of_gt pos, (positive_row h pos).1]
  next zero => simp [Rat.le_antisymm (Rat.not_lt.mp zero) (mass_bounds h).1]

-- Exact comparisons survive division by a positive common denominator.
-- In particular an exact tie cannot move to a later class.
theorem share_order (pos : 0 < mass k x) (i j : Nat) :
    share k x i < share k x j ↔ x i < x j := by
  constructor
  · intro lt
    have := Rat.mul_lt_mul_of_pos_right lt pos
    rwa [share, share, Rat.div_mul_cancel (Rat.ne_of_gt pos),
      Rat.div_mul_cancel (Rat.ne_of_gt pos)] at this
  · intro lt
    simp only [share, Rat.div_def]
    exact Rat.mul_lt_mul_of_pos_right lt (Rat.inv_pos.mpr pos)

def first (k : Nat) (x : Row) :=
  (List.range k).foldl (fun best i => if x best < x i then i else best) 0

theorem normalized_winner (width : 0 < k) (h : Nonnegative k x) :
    first k (normalize k x) = first k x ∧ (mass k x = 0 → first k x = 0) := by
  by_cases empty : mass k x = 0
  · have constant (y : Row) (eq : ∀ i < k, y i = y 0) : first k y = 0 := by
      suffices ∀ ids : List Nat, (∀ i ∈ ids, i < k) →
          ids.foldl (fun best i => if y best < y i then i else best) 0 = 0 from
        this _ (fun _ hi => List.mem_range.mp hi)
      intro ids
      induction ids with
      | nil => intros; rfl
      | cons i ids ih =>
        intro inside
        rw [List.foldl_cons, eq i (inside _ List.mem_cons_self), ite_eq_right Rat.lt_irrefl]
        exact ih fun j hj => inside j (List.mem_cons_of_mem _ hj)
    have zero := (zero_mass h).mp empty
    have original := constant x fun i hi => (zero i hi).trans (zero 0 width).symm
    rw [normalize, ite_eq_left empty, constant _ (fun _ _ => rfl), original]
    simp
  · have pos := Rat.lt_of_le_of_ne (mass_bounds h).1 (Ne.symm empty)
    simp [normalize, empty, first, share_order pos]

-- Scaling every entry by a positive factor cannot change the row,
-- including the branch taken when every entry vanishes.
theorem rescale_row (k : Nat) (x : Row) (a : Rat) (pos : 0 < a) :
    normalize k (fun i => x i * a) = normalize k x := by
  have nz := Rat.ne_of_gt pos
  have scale : mass k (fun i => x i * a) = mass k x * a := scaled_sum _ x a
  by_cases empty : mass k x = 0
  · simp [normalize, scale, empty]
  have total : mass k x * a ≠ 0 := by simp [Rat.mul_eq_zero, empty, nz]
  funext i
  rw [normalize, normalize, scale, ite_eq_right total, ite_eq_right empty, share, scale, share,
    ← Rat.mul_div_cancel (a := x i / mass k x) total, ← Rat.mul_assoc, Rat.div_mul_cancel empty]

-- Calibration averages the already normalized probability rows. Relate
-- the running buffer to a column gathered independently from every fold.
def accumulate (rows : List Row) : Row :=
  rows.foldl (fun a r i => a i + r i) (fun _ => 0)

theorem accumulated_column (rows : List Row) (i : Nat) :
    accumulate rows i = (rows.map fun r => r i).sum := by
  rw [List.sum_eq_foldl, List.foldl_map]
  suffices ∀ a : Row, rows.foldl (fun b r j => b j + r j) a i =
      rows.foldl (fun t r => t + r i) (a i) from this (fun _ => 0)
  induction rows with
  | nil => intros; rfl
  | cons x rows ih =>
    intro a
    rw [List.foldl_cons, List.foldl_cons, ih]

def mean (rows : List Row) : Row := fun i => accumulate rows i / rows.length
def unitVotes (rows : List Row) : List Voting.Block := rows.map (fun r => (r, 1))

private theorem denominator (rows : List Row) :
    Voting.total (unitVotes rows) = (rows.length : Rat) := by
  simp [Voting.total, unitVotes, Function.comp_def, List.map_const', repeated, Rat.mul_one]

theorem equal_votes (rows : List Row) (nonempty : rows ≠ []) (i : Nat) :
    mean rows i = (Voting.average (Voting.component (unitVotes rows) i)).getD 0 := by
  have denom : Voting.total (Voting.component (unitVotes rows) i) = (rows.length : Rat) := by
    simp [Voting.total, Voting.component, unitVotes, Function.comp_def, List.map_const', repeated,
      Rat.mul_one]
  have pos := Rat.natCast_pos.mpr (List.length_pos_iff.mpr nonempty)
  rw [mean, accumulated_column, Voting.average, denom, ite_eq_right (Rat.ne_of_gt pos)]
  simp [Voting.component, Voting.numerator, unitVotes, Function.comp_def, Rat.mul_one]

theorem mean_distribution (rows : List Row) (nonempty : rows ≠ [])
    (dist : ∀ r ∈ rows, Distribution k r) : Distribution k (mean rows) := by
  have pos := Rat.natCast_pos.mpr (List.length_pos_iff.mpr nonempty)
  constructor
  · intro i hi
    rw [mean, accumulated_column, Rat.div_def]
    refine Rat.mul_nonneg (sum_bounds ?_).1 (Rat.le_of_lt (Rat.inv_pos.mpr pos))
    intro p hp
    obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hp
    exact (dist r hr).1 i hi
  · rw [mass, List.map_congr_left (fun i _ => equal_votes rows nonempty i)]
    apply Voting.soft_mass
    · rw [denominator]
      exact Rat.ne_of_gt pos
    · intro p hp
      obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hp
      exact (dist r hr).2

def ensemble (k : Nat) (rows : List Row) := mean (rows.map (normalize k))

-- A zero class column in the mean needs zeros in *every* fold and no
-- uniform fallback. Missing validation positives alone are insufficient.
theorem calibrated_ensemble (width : 0 < k) (rows : List Row) (nonempty : rows ≠ [])
    (valid : ∀ r ∈ rows, Nonnegative k r) :
    Distribution k (ensemble k rows) ∧ ∀ i < k,
      (ensemble k rows i = 0 ↔ ∀ r ∈ rows, mass k r ≠ 0 ∧ r i = 0) := by
  have dist : ∀ r ∈ rows, Distribution k (normalize k r) :=
    fun r hr => (uniform_fallback width (valid r hr)).1
  constructor
  · apply mean_distribution _ (by simpa using nonempty)
    intro p hp
    obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hp
    exact dist r hr
  · intro i hi
    have pos := Rat.natCast_pos.mpr (List.length_pos_iff.mpr nonempty)
    rw [ensemble, mean, accumulated_column, List.length_map, Rat.div_def, Rat.mul_eq_zero,
      or_iff_left (Rat.ne_of_gt (Rat.inv_pos.mpr pos)), List.map_map]
    have nn : ∀ p ∈ rows.map (fun r => normalize k r i), 0 ≤ p := by
      intro p hp
      obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hp
      exact (dist r hr).1 i hi
    rw [Function.comp_def, zero_sum nn]
    simp only [List.forall_mem_map]
    exact forall_congr' fun r => forall_congr' fun hr => normalized_zero width (valid r hr) i

theorem fallback_floor (width : 0 < k) (rows : List Row)
    (valid : ∀ r ∈ rows, Nonnegative k r) (empty : ∃ r ∈ rows, mass k r = 0)
    (i : Nat) (hi : i < k) :
    1 / (k : Rat) / rows.length ≤ ensemble k rows i := by
  obtain ⟨r, hr, h0⟩ := empty
  have pos := Rat.natCast_pos.mpr (List.length_pos_iff.mpr (List.ne_nil_of_mem hr))
  rw [ensemble, mean, accumulated_column, List.length_map, Rat.div_def _ (rows.length : Rat),
    Rat.div_def _ (rows.length : Rat)]
  apply Rat.mul_le_mul_of_nonneg_right _ (Rat.le_of_lt (Rat.inv_pos.mpr pos))
  apply (sum_bounds _).2
  · exact List.mem_map.mpr ⟨_, List.mem_map_of_mem hr, (uniform_fallback width (valid r hr)).2 h0 i⟩
  · intro p hp
    obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hp
    obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hu
    exact (uniform_fallback width (valid s hs)).1.1 i hi

-- Each fold may use its own positive units. Pooling raw rows and then
-- normalizing once would instead weight a fold by its raw total.
theorem independent_units (k : Nat) (rows : List (Row × Rat))
    (positive : ∀ pair ∈ rows, 0 < pair.2) :
    ensemble k (rows.map fun p i => p.1 i * p.2) = ensemble k (rows.map Prod.fst) := by
  rw [ensemble, ensemble, List.map_map, List.map_map]
  exact congrArg mean (List.map_congr_left fun p hp => rescale_row k p.1 p.2 (positive p hp))

-- The two paths in the sigmoid predictor compute the same logit in
-- exact arithmetic. Their representable intermediate ranges differ.
theorem scaled_margin (v center scale slope intercept : Rat) (positive : 0 < scale) :
    let z := slope * (v / scale - center / scale) + intercept
    z = slope * ((v - center) / scale) + intercept ∧
      (z - intercept) * scale = slope * (v - center) := by
  have cancel := Rat.inv_mul_cancel _ (Rat.ne_of_gt positive)
  simp only [Rat.div_def]
  grind

-- In unweighted one-vs-rest isotonic calibration, a pooled block has
-- the observed positive fraction. Assume the two fitted blocks, without
-- assuming either contains a positive. Clipping uses an endpoint.
def rate (label : Nat) (block : List Nat) :=
  ((block.filter (· == label)).length : Rat) / block.length

private theorem block_rate (label : Nat) (block : List Nat) (nonempty : block ≠ []) :
    0 ≤ rate label block ∧ rate label block ≤ 1 ∧
      (rate label block = 0 ↔ label ∉ block) := by
  have pos := Rat.natCast_pos.mpr (List.length_pos_iff.mpr nonempty)
  have inv := Rat.inv_pos.mpr pos
  have size := Rat.natCast_le_natCast.mpr (List.length_filter_le (· == label) block)
  have upper := Rat.mul_le_mul_of_nonneg_right size (Rat.le_of_lt inv)
  rw [Rat.mul_inv_cancel _ (Rat.ne_of_gt pos)] at upper
  rw [rate, Rat.div_def]
  refine ⟨Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt inv), upper, ?_⟩
  simp [Rat.mul_eq_zero, Rat.ne_of_gt inv, List.filter_eq_nil_iff]
  grind

theorem isotonic_curve (held left right : List Nat) (label : Nat)
    (a : left ≠ []) (b : right ≠ []) (l : left ⊆ held) (r : right ⊆ held)
    (t : Rat) (lo : 0 ≤ t) (hi : t ≤ 1) :
    let p := rate label left + (rate label right - rate label left) * t
    0 ≤ p ∧ p ≤ 1 ∧ (label ∉ held → p = 0) := by
  obtain ⟨xl, xh, zx⟩ := block_rate label left a
  obtain ⟨yl, yh, zy⟩ := block_rate label right b
  have one : 0 ≤ 1 - t := by grind
  have lowerA := Rat.mul_nonneg xl one
  have lowerB := Rat.mul_nonneg yl lo
  have upperA := Rat.mul_le_mul_of_nonneg_right xh one
  have upperB := Rat.mul_le_mul_of_nonneg_right yh lo
  refine ⟨by grind, by grind, ?_⟩
  intro missing
  rw [zx.mpr (fun h => missing (l h)), zy.mpr (fun h => missing (r h))]
  grind

-- With no positives the initial odds are 1/(n+1). The corresponding
-- sigmoid probability already matches the smoothed target, so both
-- gradient coordinates vanish even on an asymmetric score grid.
theorem absent_platt (scores : List Rat) :
    let odds := 1 / ((scores.length : Rat) + 1)
    let p := odds * (1 + odds)⁻¹
    p = 1 / ((scores.length : Rat) + 2) ∧ 0 < p ∧ p < 1 ∧
      (scores.map fun s => (p - 1 / ((scores.length : Rat) + 2)) * s).sum = 0 ∧
      (scores.map fun _ => p - 1 / ((scores.length : Rat) + 2)).sum = 0 := by
  intro odds p
  have n := Rat.natCast_nonneg (a := scores.length)
  have prior : 0 < (scores.length : Rat) + 1 := by grind
  have pos : 0 < (scores.length : Rat) + 2 := by grind
  have a : odds * ((scores.length : Rat) + 1) = 1 := Rat.div_mul_cancel (Rat.ne_of_gt prior)
  have b : 0 < odds := by
    unfold odds
    rw [Rat.div_def, Rat.one_mul]
    exact Rat.inv_pos.mpr prior
  have c := Rat.inv_mul_cancel (1 + odds) (by grind)
  have cancel : p * ((scores.length : Rat) + 2) = 1 := by unfold p; grind
  have target : p = 1 / ((scores.length : Rat) + 2) := by
    rw [← cancel, Rat.mul_div_cancel (Rat.ne_of_gt pos)]
  have lower : 0 < p := by
    rw [target, Rat.div_def, Rat.one_mul]
    exact Rat.inv_pos.mpr pos
  have upper : p < 1 := by
    apply Rat.not_le.mp
    intro ge
    have := Rat.mul_le_mul_of_nonneg_right ge (Rat.le_of_lt pos)
    grind
  refine ⟨target, lower, upper, ?_⟩
  simp [target, Rat.sub_self, List.map_const', repeated]

-- Binary calibration fits only the larger label's curve.
def binary (p : Rat) : Row := fun j => if j = 0 then 1 - p else p

theorem binary_row (p : Rat) (lo : 0 ≤ p) (hi : p ≤ 1) :
    Distribution 2 (binary p) ∧ first 2 (binary p) = if 1 < p + p then 1 else 0 := by
  have ids : List.range 2 = [0, 1] := rfl
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · intro i _
    unfold binary
    split <;> grind
  · simp only [mass, ids, List.map_cons, List.sum_cons, binary]
    simp
    grind
  · simp [first, ids, binary]
    grind

-- The log-loss kernel forms the small probability by multiplication,
-- avoiding the subtraction of a near-unit value. The tail is an input
-- in [0,1], including a computed zero when the exponential underflows.
theorem logistic_tail (t : Rat) (negative : Bool) (lo : 0 ≤ t) (hi : t ≤ 1) :
    let head := (1 + t)⁻¹
    let p := if negative then t * head else head
    Distribution 2 (binary p) ∧ binary p 0 = (if negative then head else t * head) ∧
      (p = 0 ↔ negative = true ∧ t = 0) ∧
      t * head ≤ head ∧ (binary p 0 = binary p 1 ↔ t = 1) := by
  have pos : 0 < 1 + t := by grind
  have unit := Rat.mul_inv_cancel _ (Rat.ne_of_gt pos)
  have heavy := Rat.inv_pos.mpr pos
  have light := Rat.mul_nonneg lo (Rat.le_of_lt heavy)
  have order := Rat.mul_le_mul_of_nonneg_right hi (Rat.le_of_lt heavy)
  have tied : t * (1 + t)⁻¹ = (1 + t)⁻¹ ↔ t = 1 := by
    constructor
    · intro eq
      have := congrArg (fun z => z * (1 + t)) eq
      simp only [Rat.mul_assoc, Rat.inv_mul_cancel _ (Rat.ne_of_gt pos), Rat.mul_one] at this
      exact this
    · intro eq
      rw [eq, Rat.one_mul]
  cases negative <;> simp only [Bool.false_eq_true, ↓reduceIte, binary, Rat.mul_eq_zero] <;>
    refine ⟨(binary_row _ ?_ ?_).1, ?_, ?_⟩ <;> grind

def huber (v : Rat) := ((if v < -1 then -1 else if 1 < v then 1 else v) + 1) / 2

-- Modified Huber can genuinely vanish at finite margins. The label
-- scan uses the *unclipped* margins, not this probability row.
theorem huber_row (width : 0 < k) (scores : Row) :
    let x := fun i => huber (scores i)
    Distribution k (normalize k x) ∧ (mass k x = 0 ↔ ∀ i < k, scores i ≤ -1) := by
  have link (v : Rat) : 0 ≤ huber v ∧ (huber v = 0 ↔ v ≤ -1) := by
    unfold huber
    split
    · grind
    · split <;> grind
  intro x
  have h : Nonnegative k x := fun i _ => (link (scores i)).1
  refine ⟨(uniform_fallback width h).1, (zero_mass h).trans ?_⟩
  exact forall_congr' fun i => forall_congr' fun _ => (link (scores i)).2

end Normalization
