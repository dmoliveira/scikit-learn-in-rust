import FoldMeans

namespace DeletedScores

open FoldMeans

-- Fix a penalty in the Ridge deletion path. Its stored plane is indexed
-- by (row, response). The loss already includes the sample weight.
abbrev Plane := Nat → Nat → Rat

def cells (rows targets : List Nat) (loss : Plane) :=
  rows.flatMap fun i => targets.map (loss i)

theorem plane_size (rows targets : List Nat) (loss : Plane) :
    (cells rows targets loss).length = rows.length * targets.length := by
  simp [cells, List.length_flatMap, List.map_const', List.sum_replicate_nat]

private theorem mapped_zero (ts : List Nat) (f : Nat → Rat) (h : ∀ t ∈ ts, f t = 0) :
    (ts.map f).sum = 0 := by
  induction ts with
  | nil => rfl
  | cons t ts ih =>
    obtain ⟨head, tail⟩ := List.forall_mem_cons.mp h
    rw [List.map_cons, List.sum_cons, head, Rat.zero_add, ih tail]

-- The implementation never calls the deletion formula on a masked row.
-- The optional stored plane has zeros at those positions.
theorem skipped_rows (rows targets : List Nat) (loss : Plane) (active : Nat → Bool)
    (masked : ∀ i ∈ rows, active i = false → ∀ t ∈ targets, loss i t = 0) :
    (cells (rows.filter active) targets loss).sum = (cells rows targets loss).sum := by
  induction rows with
  | nil => rfl
  | cons i rows ih =>
    obtain ⟨first, rest⟩ := List.forall_mem_cons.mp masked
    have step (xs : List Nat) : (cells (i :: xs) targets loss).sum =
        (targets.map (loss i)).sum + (cells xs targets loss).sum := by
      simp only [cells, List.flatMap_cons, List.sum_append]
    rw [List.filter_cons, step]
    split
    · rw [step, ih rest]
    next off =>
      rw [mapped_zero _ _ (first (by simpa using off)), Rat.zero_add, ih rest]

-- For separate penalties, targets is a singleton. For a shared penalty,
-- use the entire response list. In both cases keep the unfiltered size.
theorem deleted_mean (p : Policy) (rows targets : List Nat) (loss : Plane) (active : Nat → Bool)
    (nr : 0 < rows.length) (nt : 0 < targets.length)
    (masked : ∀ i ∈ rows, active i = false → ∀ t ∈ targets, loss i t = 0)
    (smaller : Bool) (high q : Rat) :
    let xs := cells (rows.filter active) targets loss
    finish (resize (xs.foldl (add p) zero) smaller) (rows.length * targets.length : Nat) high q =
      mean (cells rows targets loss) := by
  intro xs
  rw [scaled_fold p xs (Nat.mul_pos nr nt), mean, plane_size]
  exact congrArg (· / ((rows.length * targets.length : Nat) : Rat))
    (skipped_rows rows targets loss active masked)

theorem single_response (rows : List Nat) (loss : Plane) (t : Nat) :
    cells rows [t] loss = rows.map (fun i => loss i t) := by
  induction rows <;> simp_all [cells]

private theorem add_columns (ts : List Nat) (f g : Nat → Rat) :
    (ts.map fun t => f t + g t).sum = (ts.map f).sum + (ts.map g).sum := by
  induction ts with
  | nil => simp [Rat.zero_add]
  | cons t ts ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    grind

theorem column_totals (rows targets : List Nat) (loss : Plane) :
    (cells rows targets loss).sum =
      (targets.map fun t => (rows.map fun i => loss i t).sum).sum := by
  induction rows with
  | nil =>
    simp only [cells, List.flatMap_nil, List.sum_nil, List.map_nil]
    exact (mapped_zero targets (fun _ => 0) (fun _ _ => rfl)).symm
  | cons i rows ih =>
    simp only [cells, List.flatMap_cons, List.sum_append, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih, add_columns]

-- This equality concerns exact errors. Rounding each target score first
-- and then averaging need not agree with rounding once at the end.
theorem shared_loss (rows targets : List Nat) (loss : Plane) :
    mean (cells rows targets loss) =
      mean (targets.map fun t => mean (rows.map fun i => loss i t)) := by
  have scale (ts : List Nat) (f : Nat → Rat) (r : Rat) :
      (ts.map fun t => f t * r).sum = (ts.map f).sum * r := by
    induction ts with
    | nil => simp
    | cons t ts ih => simp only [List.map_cons, List.sum_cons, ih, Rat.add_mul]
  simp only [mean, plane_size, column_totals, List.length_map, Rat.natCast_mul, Rat.div_def,
    Rat.inv_mul_rev]
  rw [scale]
  grind

-- An exact cost can be ranked by the *negative* score used by argmax.
-- All statements about exact optima require that the computed comparisons
-- preserve this order, including ties.
def First (n : Nat) (cost : Nat → Rat) (a : Nat) :=
  a < n ∧ ∀ b < n, cost a ≤ cost b ∧ (cost a = cost b → a ≤ b)

theorem ranked_penalty (cost : Nat → Rat) (score : Nat → Int) {n : Nat} (size : 0 < n)
    (rank : ∀ i < n, ∀ j < n, score i ≤ score j ↔ cost j ≤ cost i) :
    First n cost (Selection.bestIndex score n) := by
  obtain ⟨bound, best⟩ := Selection.best_index score n size
  refine ⟨bound, ?_⟩
  intro i hi
  obtain ⟨wins, tie⟩ := best i hi
  refine ⟨(rank i hi _ bound).mp wins, ?_⟩
  intro eq
  exact tie (Int.le_antisymm wins ((rank _ bound i hi).mpr (by rw [eq]; exact Rat.le_refl)))

private theorem sum_equality (ts : List Nat) (a b : Nat → Rat) (le : ∀ t ∈ ts, a t ≤ b t) :
    (ts.map a).sum ≤ (ts.map b).sum ∧
    ((ts.map a).sum = (ts.map b).sum ↔ ∀ t ∈ ts, a t = b t) := by
  induction ts with
  | nil => simp
  | cons t ts ih =>
    obtain ⟨head, tail⟩ := List.forall_mem_cons.mp le
    obtain ⟨bound, iff⟩ := ih tail
    simp only [List.forall_mem_cons, List.map_cons, List.sum_cons, ← iff]
    grind

-- Separate optima weakly improve the mean cost of ANY common candidate.
-- Equality means it minimizes every column, even when the earliest tied
-- position differs across columns.
theorem separate_optima (ts : List Nat) (cost : Plane) (best : Nat → Nat)
    {n a : Nat} (nonempty : 0 < ts.length) (valid : a < n)
    (selected : ∀ t ∈ ts, First n (cost t) (best t)) :
    let each := mean (ts.map fun t => cost t (best t))
    let shared := mean (ts.map fun t => cost t a)
    each ≤ shared ∧ (each = shared ↔ ∀ t ∈ ts, cost t (best t) = cost t a) := by
  obtain ⟨le, eq⟩ := sum_equality ts (fun t => cost t (best t)) (fun t => cost t a)
    (fun t ht => ((selected t ht).2 a valid).1)
  refine ⟨?_, (mean_comparison _ _ (by simp) (by simpa)).2.trans eq⟩
  simp only [mean, List.length_map, Rat.div_def]
  exact Rat.mul_le_mul_of_nonneg_right le
    (Rat.le_of_lt (Rat.inv_pos.mpr (Rat.natCast_pos.mpr nonempty)))

theorem unanimous_penalty (ts : List Nat) (cost : Plane) {n a b : Nat}
    (nonempty : 0 < ts.length) (selected : ∀ t ∈ ts, First n (cost t) a)
    (shared : First n (fun i => mean (ts.map fun t => cost t i)) b) : b = a := by
  obtain ⟨t, ht⟩ := List.exists_mem_of_ne_nil ts (List.length_pos_iff.mp nonempty)
  obtain ⟨each, tie⟩ := separate_optima ts cost (fun _ => a) nonempty shared.1 selected
  obtain ⟨wins, earlier⟩ := shared.2 a (selected t ht).1
  have eq := Rat.le_antisymm each wins
  exact Nat.le_antisymm (earlier eq.symm) (((selected t ht).2 b shared.1).2 (tie.mp eq t ht))

-- The final spectral solve reads penalty t % alpha.len() for response t.
-- Shared fits store just one entry; separate fits store one per response.
theorem refit_penalty (k t : Nat) (ht : t < k) (shared : Rat) (per : Nat → Rat) :
    let choices := (List.range k).map per
    [shared][t % [shared].length]? = some shared ∧
      choices[t % choices.length]? = some (per t) := by
  simp [Nat.mod_one, Nat.mod_eq_of_lt ht, ht]

end DeletedScores
