import SplitSnapshots
import PooledCalibration

namespace FoldColumns

open CrossFit FoldBuffers SplitSnapshots

-- Only the first consumer sees the original input. A frozen wrapper
-- consumes all supplied columns even if its payload once trained on a
-- square kernel. It is not a skipped step: later steps see its output.
inductive Input where
  | skip
  | fit (pairwise : Bool)
  | frozen (payload : Input)
  | seq (left right : Input)

def first : Input → Option Bool
  | .skip => none
  | .fit b => some b
  | .frozen _ => some false
  | .seq a b => (first a).or (first b)

def active : Input → List Bool
  | .skip => []
  | .fit b => [b]
  | .frozen _ => [false]
  | .seq a b => active a ++ active b

theorem first_consumer (p : Input) : first p = (active p).head? := by
  induction p with
  | seq a b left right => rw [first, active, List.head?_append, left, right]
  | _ => rfl

def pairwise (p : Input) := (first p).getD false

theorem training_axis (p : Input) :
    pairwise p = true ↔ ∃ tail, active p = true :: tail := by
  rw [pairwise, first_consumer, ← List.head?_eq_some_iff]
  cases (active p).head? <;> simp

theorem frozen_prefix (before payload after : Input) (empty : active before = []) :
    pairwise (.seq before (.seq (.frozen payload) after)) = false := by
  rw [pairwise, first, first_consumer before, empty]
  rfl

-- Assume two input axes and previously checked fold rows. Only a new
-- pairwise fit equates their sizes; equal sizes alone never pick a mode.
def columns (localFit : Bool) (width : Nat) (train : List Nat) :=
  if localFit then train else List.range width

def checkedColumns (p : Input) (n width : Nat) (train : List Nat) :=
  if pairwise p && n != width then none else some (columns (pairwise p) width train)

theorem input_contract (p : Input) (n width : Nat) (train ids : List Nat) :
    checkedColumns p n width train = some ids ↔
      if (active p).head? = some true then n = width ∧ ids = train
      else ids = List.range width := by
  rw [← first_consumer]
  cases h : first p with
  | none => simp [checkedColumns, columns, pairwise, h]; exact eq_comm
  | some b =>
    cases b <;> by_cases shape : n = width <;>
      simp [checkedColumns, columns, pairwise, h, shape] <;> exact eq_comm

variable {X Y C A E : Type}

def batch (p : Input) (width : Nat) (x : Nat → Nat → X) (f : Fold) (rows : List Nat) :=
  kernelBlock x rows (columns (pairwise p) width f.train)

-- A local column indexes both matrices and the training target vector.
theorem training_cell {p : Input} (localFit : pairwise p = true) (width : Nat)
    (x : Nat → Nat → X) (y : Nat → Y) (f : Fold) (rows : List Nat)
    {r c i j : Nat} (row : rows[r]? = some i) (col : f.train[c]? = some j) :
    ((batch p width x f rows)[r]?.bind fun v => v[c]?) = some (x i j) ∧
      (f.train.map y)[c]? = some (y j) ∧ (rows.map y)[r]? = some (y i) := by
  simp only [batch, columns, localFit, ite_true]
  exact pairwise_cell x y f rows r c i j row col

-- External columns have their own identity space. In particular c is
-- not translated through train, even when the query batch is square.
theorem fixed_cell {p : Input} (fixed : pairwise p = false) {width : Nat}
    (x : Nat → Nat → X) (y : Nat → Y) (f : Fold) (rows : List Nat)
    {r c i : Nat} (row : rows[r]? = some i) (col : c < width) :
    ((batch p width x f rows)[r]?.bind fun v => v[c]?) = some (x i c) ∧
      (rows.map y)[r]? = some (y i) := by
  simp [batch, columns, fixed, kernelBlock, row, List.getElem?_range col]

-- For a nonempty side a single projected matrix works for every input
-- iff both policies agree or the training indices are the identity.
-- In particular an all-row permutation need not be safe to reuse.
theorem shared_block (p q : Input) (width : Nat) (f : Fold) (rows : List Nat)
    (seen : rows ≠ []) :
    (∀ x : Nat → Nat → Nat, batch p width x f rows = batch q width x f rows) ↔
      pairwise p = pairwise q ∨ f.train = List.range width := by
  constructor
  · intro same
    obtain ⟨r, hr⟩ := List.exists_mem_of_ne_nil rows seen
    have h := List.map_inj_left.mp (same (fun _ j => j)) r hr
    change (columns (pairwise p) width f.train).map id =
      (columns (pairwise q) width f.train).map id at h
    rw [List.map_id, List.map_id] at h
    cases hp : pairwise p <;> cases hq : pairwise q <;>
      simp [columns, hp, hq] at h ⊢
    · exact h.symm
    · exact h
  · rintro (same | all) x
    · rw [batch, batch, same]
    · simp [batch, columns, all]

-- Changing a held-out kernel column cannot alter either local matrix.
-- The held-out row itself can still affect the scores.
theorem excluded_column {p : Input} (localFit : pairwise p = true) (width : Nat)
    (x z : Nat → Nat → X) (f : Fold) (rows : List Nat)
    {i : Nat} (excluded : i ∉ f.train) (same : ∀ r c, c ≠ i → x r c = z r c) :
    batch p width x f rows = batch p width z f rows := by
  simp only [batch, columns, localFit, ite_true, kernelBlock]
  exact List.map_congr_left fun r _ =>
    List.map_congr_left fun c hc => same r c (fun eq => excluded (eq ▸ hc))

-- Pooled calibration and stacking place the batches back in original
-- order. For a fixed row-wise function this recovers one direct call
-- with the external columns, regardless of the new training plans.
theorem external_scatter {p : Input} (fixed : pairwise p = false)
    {plan : Nat → Fold} {k n : Nat} (ok : ClassColumns.Accepted plan k n)
    (width : Nat) (x : Nat → Nat → X) (respond : List X → A) (init : Nat → A) :
    let held := fun f => (batch p width x (plan f) (plan f).test).map respond
    (List.range n).map (PooledCalibration.scatter plan k held init) =
      (kernelBlock x (List.range n) (List.range width)).map respond := by
  simp only [batch, columns, fixed, Bool.false_eq_true, ite_false, kernelBlock, List.map_map]
  exact PooledCalibration.frozen_rows ok _ init

-- Project the two gathered sides after choosing each candidate. The
-- comparison evaluates independent source-coordinate requests in order,
-- including the first failed shape check or fit/score callback.
theorem candidate_inputs (cs : List C) (input : C → Input) (plan : List Fold)
    (n width : Nat) (x : Nat → Nat → X) (y : Nat → Y) (badShape : E)
    (call : A → C → Data (List X) Y → Except E A) (state : A) :
    cs.foldlM (fun a c => plan.foldlM (fun v f =>
      match checkedColumns (input c) n width f.train with
      | none => .error badShape
      | some ids => call v c (pairs (project (fun row => ids.map row) (gather x y f)) y)
    ) a) state =
    (requests cs plan).foldlM (fun a cf =>
      let localFit := (active (input cf.1)).head? = some true
      if localFit ∧ n ≠ width then .error badShape else
        let ids := if localFit then cf.2.train else List.range width
        call a cf.1 (direct (fun i => ids.map (x i)) y cf.2)) state := by
  rw [ordered_requests]
  congr 1
  funext a cf
  dsimp only
  rw [← first_consumer]
  cases h : first (input cf.1) with
  | none => simp [checkedColumns, pairwise, h, columns, (projected_fold _ _ _ _).2, direct]
  | some b =>
    cases b <;> by_cases square : n = width <;>
      simp [checkedColumns, pairwise, h, square, columns, (projected_fold _ _ _ _).2, direct]

-- Slice a materialized outer block, with local row and column offsets.
-- The bounds below make both fallback values unreachable.
def resolve (source ids : List Nat) := ids.map fun i => source[i]?.getD 0

def submatrix (pad : X) (matrix : List (List X)) (rows cols : List Nat) :=
  rows.map fun i => cols.map fun j =>
    (matrix[i]?.bind fun row => row[j]?).getD pad

theorem source_block (pad : X) (x : Nat → Nat → X)
    (outerRows outerCols rows cols : List Nat)
    (validRows : ∀ i ∈ rows, i < outerRows.length)
    (validCols : ∀ j ∈ cols, j < outerCols.length) :
    submatrix pad (kernelBlock x outerRows outerCols) rows cols =
      kernelBlock x (resolve outerRows rows) (resolve outerCols cols) := by
  simp only [submatrix, kernelBlock, resolve, List.map_map, Function.comp_def]
  refine List.map_congr_left fun i hi => List.map_congr_left fun j hj => ?_
  simp [List.getElem?_eq_getElem (validRows i hi), List.getElem?_eq_getElem (validCols j hj)]

-- Composing the same policy twice keeps every external column or
-- translates the inner training indices through the outer training rows.
theorem nested_block (p : Input) (width : Nat) (pad : X) (x : Nat → Nat → X)
    (outer inner : Fold) (rows : List Nat)
    (valid : ∀ i ∈ rows, i < outer.train.length)
    (fit : ∀ i ∈ inner.train, i < outer.train.length) :
    let outerCols := columns (pairwise p) width outer.train
    let innerCols := columns (pairwise p) outerCols.length inner.train
    submatrix pad (batch p width x outer outer.train) rows innerCols =
      kernelBlock x (resolve outer.train rows)
        (columns (pairwise p) width (resolve outer.train inner.train)) := by
  dsimp only [batch]
  cases mode : pairwise p with
  | true => exact source_block pad x _ _ _ _ valid fit
  | false =>
    simp only [columns, Bool.false_eq_true, ite_false, List.length_range]
    rw [source_block pad x _ _ _ _ valid (by simp)]
    have full : resolve (List.range width) (List.range width) = List.range width := by
      apply List.ext_getElem (by simp [resolve])
      intro i _ hi
      have bound : i < width := by simpa using hi
      simp [resolve, List.getElem?_range bound]
    rw [full]

theorem nested_targets (pad : Y) (y : Nat → Y) (outer rows : List Nat)
    (valid : ∀ i ∈ rows, i < outer.length) :
    rows.map (fun i => (outer.map y)[i]?.getD pad) = (resolve outer rows).map y := by
  rw [resolve, List.map_map]
  apply List.map_congr_left
  intro i hi
  simp [List.getElem?_eq_getElem (valid i hi)]

-- Row positions in an inner split are not source identities. No two
-- disjoint sides can share an original example, for *all* valid inner
-- splits, exactly when the outer training list has no repeated row.
def Separate (train test : List Nat) := ∀ i ∈ train, i ∉ test

theorem nested_separation (outer : List Nat) :
    (∀ train test, (∀ i ∈ train, i < outer.length) → (∀ j ∈ test, j < outer.length) →
      Separate train test → Separate (resolve outer train) (resolve outer test)) ↔
    outer.Nodup := by
  rw [List.nodup_iff_pairwise_ne, List.pairwise_iff_getElem]
  constructor
  · intro separate i j hi hj lt
    have single := separate [i] [j] (by simpa) (by simpa)
      (by simp [Separate, Nat.ne_of_lt lt])
    simpa [Separate, resolve, List.getElem?_eq_getElem hi, List.getElem?_eq_getElem hj] using single
  · intro unique train test fit held apart source left right
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp left
    obtain ⟨j, hj, eq⟩ := List.mem_map.mp right
    have a := fit i hi
    have b := held j hj
    simp only [List.getElem?_eq_getElem a, List.getElem?_eq_getElem b, Option.getD_some] at eq
    rcases Nat.lt_trichotomy i j with lt | same | gt
    · exact unique i j a b lt eq.symm
    · exact apart i hi (same ▸ hj)
    · exact unique j i b a gt eq

end FoldColumns
