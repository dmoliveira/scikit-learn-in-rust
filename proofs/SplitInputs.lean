import CallbackBuffers
import IndexedTraining
import SplitSnapshots

namespace SplitInputs

open CrossFit (Fold)
open SplitSnapshots

-- Physical addresses after input conversion. A feature row may use
-- dense cells or several CSR arrays. Responses include any weight and
-- can be empty for covariance. Views may overlap one another or options.
structure Layout where
  options : List Nat
  features : Nat → List Nat
  responses : Nat → List Nat

def cells (l : Layout) (i : Nat) := l.features i ++ l.responses i
def reads (l : Layout) (ids : List Nat) := l.options ++ ids.flatMap (cells l)
def visits (plan : List Fold) := plan.flatMap fun f => f.train ++ f.test

variable {A S X Y W : Type} {n m i : Nat} {plan : List Fold} {l : Layout}
  {saved writes : List Nat} {before later : Nat → A}

def row (l : Layout) (mem : Nat → A) (i : Nat) :=
  ((l.features i).map mem, (l.responses i).map mem)

-- The implementation may keep validation IDs and gather some fields
-- later. The specification reads the two complete rows at once.
def batches (l : Layout) (plan : List Fold) (mem : Nat → A) :=
  let x := fun i => (row l mem i).1
  let y := fun i => (row l mem i).2
  plan.map fun f => FoldBuffers.pairs (FoldBuffers.gather x y f) y

theorem gathered (l : Layout) (plan : List Fold) (mem : Nat → A) :
    batches l plan mem =
      plan.map (fun f => (f.train.map (row l mem), f.test.map (row l mem))) := by
  simp only [batches, FoldBuffers.paired_rows]

theorem row_iff (l : Layout) (a b : Nat → A) (i : Nat) :
    row l a i = row l b i ↔ ∀ j ∈ cells l i, a j = b j := by
  simp only [row, cells, Prod.mk.injEq, List.map_inj_left, List.forall_mem_append]

-- Equality of the ordered fold inputs, before any scoring. This is a
-- necessary condition for *all* consumers, not for a particular score.
theorem folds_iff (l : Layout) (plan : List Fold) (a b : Nat → A) :
    ((l.options.map a, batches l plan a) = (l.options.map b, batches l plan b)) ↔
      ∀ j ∈ reads l (visits plan), a j = b j := by
  simp only [gathered, reads, visits, Prod.mk.injEq, List.map_inj_left,
    List.forall_mem_append, List.forall_mem_flatMap, row_iff]

-- Materialize the same full batch for an automatic grid, input
-- checks or the final refit, even when no fold requests some rows.
def inputs (l : Layout) (n : Nat) (plan : List Fold) (mem : Nat → A) :=
  (l.options.map mem, batches l plan mem, (List.range n).map (row l mem))

def Inside (n : Nat) (plan : List Fold) := ∀ i ∈ visits plan, i < n

theorem inputs_iff (inside : Inside n plan) (l : Layout) (a b : Nat → A) :
    inputs l n plan a = inputs l n plan b ↔ ∀ j ∈ reads l (List.range n), a j = b j := by
  simp only [inputs, reads, Prod.mk.injEq, List.map_inj_left, List.forall_mem_append,
    List.forall_mem_flatMap, row_iff]
  refine ⟨fun h => ⟨h.1, h.2.2⟩, fun h => ⟨h.1, ?_, h.2⟩⟩
  have same : ∀ j ∈ reads l (visits plan), a j = b j :=
    List.forall_mem_append.mpr ⟨h.1, List.forall_mem_flatMap.mpr fun i hi =>
      h.2 i (List.mem_range.mpr (inside i hi))⟩
  exact (Prod.mk.inj ((folds_iff l plan a b).mpr same)).2

-- Save only some addresses before invoking the splitter. A solver may
-- borrow the rest until the terminal call has completed.
def protect (saved : List Nat) (before later : Nat → A) (j : Nat) :=
  if j ∈ saved then before j else later j

def Covered (view saved writes : List Nat) :=
  ∀ j ∈ view, j ∈ writes → j ∈ saved

theorem protected_row (safe : Covered (reads l (List.range n)) saved writes)
    (changed : ∀ j, j ∉ writes → later j = before j) (inside : i < n) :
    row l (protect saved before later) i = row l before i := by
  apply (row_iff ..).mpr
  intro j hj
  have use := safe j (List.mem_append_right _
    (List.mem_flatMap_of_mem (List.mem_range.mpr inside) hj))
  exact ite_eq_left_iff.mpr fun late => changed j (mt use late)

-- Even a one-bit difference can be observed. For fixed output indices,
-- the sharp criterion is disjointness of the *unsaved* reads and writes.
theorem protect_iff (view saved writes : List Nat) :
    (∀ a b : Nat → Bool, (∀ j, j ∉ writes → b j = a j) →
      ∀ j ∈ view, protect saved a b j = a j) ↔ Covered view saved writes := by
  have rule (a b : Nat → Bool) :
      (∀ j ∈ view, protect saved a b j = a j) ↔
        (view.filter (· ∉ saved)).map b = (view.filter (· ∉ saved)).map a := by
    simp [protect, List.map_inj_left, ite_eq_left_iff]
  simp only [rule, CallbackBuffers.borrow_iff, List.forall_mem_filter, decide_eq_true_eq]
  unfold Covered
  grind

theorem fold_borrow (l : Layout) (plan : List Fold) (saved writes : List Nat) :
    (∀ a b : Nat → Bool, (∀ j, j ∉ writes → b j = a j) →
      let mem := protect saved a b
      (l.options.map mem, batches l plan mem) = (l.options.map a, batches l plan a)) ↔
      Covered (reads l (visits plan)) saved writes := by
  simp only [folds_iff, protect_iff]

theorem refit_borrow (inside : Inside n plan) (l : Layout) (saved writes : List Nat) :
    (∀ a b : Nat → Bool, (∀ j, j ∉ writes → b j = a j) →
      inputs l n plan (protect saved a b) = inputs l n plan a) ↔
      Covered (reads l (List.range n)) saved writes := by
  simp only [inputs_iff inside, protect_iff]

-- A gap in logical IDs is not enough: an omitted cell may alias a
-- selected input. Give the exact condition for a hidden one-bit write.
theorem unseen_write (inside : Inside n plan) (l : Layout) (j : Nat)
    (live : j ∈ reads l (List.range n)) :
    let a := fun _ : Nat => false
    let b := fun k => decide (k = j)
    ((l.options.map b, batches l plan b) = (l.options.map a, batches l plan a) ∧
      inputs l n plan b ≠ inputs l n plan a) ↔ j ∉ reads l (visits plan) := by
  simp only [folds_iff, ne_eq, inputs_iff inside, decide_eq_false_iff_not]
  grind

section External

variable {ps : List (Pair S)} {s : S} {borrow : Pair S → Bool} {finish : S → S}

-- The reference replays each prefix separately to read the two sides
-- at their respective yields. It does not consult the terminal state.
def replay (ps : List (Pair S)) (s : S) :=
  ps.zipIdx.map fun q => decode (yielded ((ps.take q.2).foldl after s) q.1)

theorem native_schedule (axis : n ≤ m) (stable : Stable borrow ps)
    (fits : ∀ r ∈ (snapshot borrow finish ps s).1, r.1.Fits m ∧ r.2.Fits m)
    (ok : prepare (native m n) (snapshot borrow finish ps s).1 = some plan) :
    plan = replay ps s ∧ Inside n plan := by
  have valid := (accepted_plan _ _ _).mp ((native_plan m n _ axis fits).symm.trans ok)
  constructor
  · apply List.ext_getElem?
    intro k
    simp only [replay, List.getElem?_map, List.getElem?_zipIdx, Nat.zero_add]
    cases hit : ps[k]? with
    | some p => exact (native_fold axis stable hit fits ok).2
    | none =>
      apply List.getElem?_eq_none_iff.mpr
      rw [valid.2.2, List.length_map, (snapshot_size ..).1]
      exact List.getElem?_eq_none_iff.mp hit
  · have bound (r : Side) (hr : r.Valid n) : ∀ i ∈ r.rows, i < n :=
      ((checked_rows n r r.rows).mp (by simp [checked, hr])).2.2.2
    rw [valid.2.2]
    simp only [Inside, visits, List.forall_mem_flatMap, List.forall_mem_map, decode,
      List.forall_mem_append]
    exact fun r hr => ⟨bound _ (valid.2.1 r hr).1, bound _ (valid.2.1 r hr).2⟩

-- Features, responses, weights and settings may all share the iterator's
-- state. Only values captured before the *first* yield are protected.
-- The reference uses the same splitter transitions, not a pure splitter.
theorem native_inputs (axis : n ≤ m) (stable : Stable borrow ps)
    (fits : ∀ r ∈ (snapshot borrow finish ps s).1, r.1.Fits m ∧ r.2.Fits m)
    (ok : prepare (native m n) (snapshot borrow finish ps s).1 = some plan)
    (heap : S → Nat → A) (safe : Covered (reads l (List.range n)) saved writes)
    (changed : ∀ j, j ∉ writes → heap (finish (ps.foldl after s)) j = heap s j) :
    let mem := protect saved (heap s) (heap (snapshot borrow finish ps s).2)
    inputs l n plan mem = inputs l n (replay ps s) (heap s) := by
  obtain ⟨schedule, inside⟩ := native_schedule axis stable fits ok
  rw [(snapshot_size ..).2, ← schedule]
  apply (inputs_iff inside ..).mpr
  intro j hj
  exact ite_eq_left_iff.mpr fun late => changed j (mt (safe j hj) late)

end External

-- Tile boundaries need agree only on their flattened order. Decode
-- feature j, target t and the weight from their original row blocks.
theorem packed_triples (safe : Covered (reads l (List.range n)) saved writes)
    (changed : ∀ j, j ∉ writes → later j = before j)
    {ids : List Nat} (inside : ∀ i ∈ ids, i < n)
    {features targets : List (List Nat)} (fx : features.flatten = ids) (fy : targets.flatten = ids)
    (x : List A → Nat → X) (y : List A → Nat → Y) (w : List A → W) (j t : Nat) :
    let r := row l (protect saved before later)
    (IndexedTraining.dense (fun i => x (r i).1) features j).zip
      ((IndexedTraining.dense (fun i => y (r i).2) targets t).zip (ids.map fun i => w (r i).2)) =
      ids.map (fun i => let q := row l before i; (x q.1 j, y q.2 t, w q.2)) := by
  intro r
  rw [IndexedTraining.training_triples _ _ _ fx fy]
  apply List.map_congr_left
  intro i hi
  rw [show r i = row l before i from protected_row safe changed (inside i hi)]

theorem packed_sparse (safe : Covered (reads l (List.range n)) saved writes)
    (changed : ∀ j, j ∉ writes → later j = before j)
    {ids : List Nat} (inside : ∀ i ∈ ids, i < n)
    (decodeRow : List A → IndexedTraining.Row X) (j : Nat) :
    IndexedTraining.scatter (fun i => decodeRow (row l (protect saved before later) i).1) ids j =
      IndexedTraining.transpose (ids.map fun i => decodeRow (row l before i).1) j := by
  rw [IndexedTraining.sparse_column]
  congr 1
  apply List.map_congr_left
  intro i hi
  rw [protected_row safe changed (inside i hi)]

end SplitInputs
