import CallbackBuffers
import DocumentCounts
import FeatureMask

namespace FeatureRows

open SparseVariance (Row Ordered)
open BranchLayout (widths)

-- The interchange format stores the column and payload separately.
-- Payloads need no arithmetic or equality: this includes signed zero,
-- NaN bit patterns and contributions awaiting a narrower dtype cast.
structure Buffer (A : Type) where
  index : IndicatorRows.Buffer
  values : List A

variable {A S X : Type} {rows : List (Row A)} {row : Row A} {i j k : Nat}

def empty : Buffer A := ⟨⟨[], [0]⟩, []⟩

def push (b : Buffer A) (r : Row A) : Buffer A :=
  ⟨IndicatorRows.push b.index (r.map Prod.fst), b.values ++ r.map Prod.snd⟩

def pack (rows : List (Row A)) := rows.foldl push empty

def read (b : Buffer A) (i : Nat) : Option (Row A) := do
  let lo ← b.index.ptr[i]?
  let hi ← b.index.ptr[i+1]?
  return ((b.index.cols.drop lo).take (hi-lo)).zip ((b.values.drop lo).take (hi-lo))

theorem appended (rows : List (Row A)) (b : Buffer A) :
    rows.foldl push b =
      ⟨(rows.map (List.map Prod.fst)).foldl IndicatorRows.push b.index,
        b.values ++ rows.flatten.map Prod.snd⟩ := by
  induction rows generalizing b with
  | nil => simp
  | cons r rs ih => rw [List.foldl_cons, ih]; simp [push]

theorem packed (rows : List (Row A)) :
    pack rows = ⟨⟨rows.flatten.map Prod.fst, Sampling.offsets 0 (widths rows)⟩,
      rows.flatten.map Prod.snd⟩ := by
  rw [pack, appended]
  have index := IndicatorRows.packed (rows.map (List.map Prod.fst))
  simp only [IndicatorRows.pack, widths, List.map_map, Function.comp_def, List.length_map] at index
  simp [empty, index, widths]

theorem endpoints (rows : List (Row A)) :
    let b := pack rows
    b.index.ptr.length = rows.length + 1 ∧ b.index.ptr.head? = some 0 ∧
      b.index.ptr.getLast? = some b.values.length ∧ b.index.cols.length = b.values.length := by
  simp [packed, widths, Sampling.offsets, List.length_flatten, List.sum_eq_foldl,
    List.getLast?_scanl, Function.comp_def]

-- Use one pair of offsets, computed from indices, to slice both arrays.
-- A valid empty row reads some []; beyond the last row reads none.
theorem read_packed (rows : List (Row A)) (i : Nat) : read (pack rows) i = rows[i]? := by
  by_cases inside : i < rows.length
  · have hit := List.getElem?_eq_getElem inside
    rw [read, packed, BranchLayout.boundary _ i (by simp [widths]; omega),
      BranchLayout.boundary _ (i+1) (by simpa [widths]), hit]
    have cut := BranchLayout.fitted_slice rfl hit
    apply congrArg some
    symm
    apply List.zip_of_prod <;> conv => lhs; rw [← cut, BranchLayout.portion, List.map_take, List.map_drop]
  · have len := (endpoints rows).1
    simp [read, List.getElem?_eq_none (show (pack rows).index.ptr.length ≤ i+1 by omega),
      List.getElem?_eq_none (show rows.length ≤ i by omega)]

theorem same_boundary (hit : rows[i]? = some row) :
    (pack rows).index.ptr[i]? = (pack rows).index.ptr[i+1]? ↔ row = [] := by
  have h := (List.getElem?_eq_some_iff.mp hit).choose
  have size : (widths rows)[i]? = some row.length := by simp [widths, hit]
  rw [packed, BranchLayout.boundary _ i (by simp [widths]; omega),
    BranchLayout.boundary _ (i+1) (by simpa [widths])]
  simp [BranchLayout.start, List.take_add_one, size]

theorem pack_iff (a b : List (Row A)) : pack a = pack b ↔ a = b := by
  refine ⟨fun h => List.ext_getElem? fun i => ?_, congrArg pack⟩
  rw [← read_packed, ← read_packed b, h]

theorem batches (blocks : List (List (Row A))) :
    blocks.foldl (fun b rs => rs.foldl push b) empty = pack blocks.flatten :=
  Streaming.ordered_row_groups ..

section Stream

open ParameterTable (Field advance capture)
open CallbackBuffers (Call reset saved scratch result)

-- Fetch the next record, expand or hash its live values, append it,
-- then resume the producer. A view can depend on arbitrary shared state.
def emit (st : Buffer A × S) (q : Field S (Row A)) :=
  let next := q.move st.2
  (push st.1 (q.view next), next)

theorem fused (events : List (Field S (Row A))) (s : S) (b : Buffer A) :
    events.foldl emit (b, s) =
      (((capture events s).1.map Prod.snd).foldl push b, events.foldl advance s) := by
  induction events generalizing s b with
  | nil => rfl
  | cons q qs ih =>
    rw [List.foldl_cons, emit, ih]
    rfl

def stream (x : X) (s : S) (events : List (Call X S (Row A))) :=
  ((events.map (reset x)).foldl emit (empty, (x, s))).1

theorem stream_row (x : X) (s : S) {events : List (Call X S (Row A))}
    {q : Call X S (Row A)} (hit : events[i]? = some q) :
    read (stream x s events) i = some (result x (scratch x s (events.take i)) q) := by
  rw [stream, fused]
  change read (pack (saved x s events)) i = _
  rw [read_packed, CallbackBuffers.immediate_read x s hit]

theorem sealed (x : X) (s : S) (before later : List (Call X S (Row A))) (hi : i < before.length) :
    read (stream x s (before ++ later)) i = read (stream x s before) i := by
  have hit := List.getElem?_eq_getElem hi
  rw [stream_row x s (show (before ++ later)[i]? = some before[i] by
        rwa [List.getElem?_append_left hi]), stream_row x s hit,
      List.take_append_of_le_length (Nat.le_of_lt hi)]

end Stream

section Dictionary

-- Ranks stand for the order of distinct expanded string keys. A lookup
-- decides whether to write; no branch of this encoder tests the value.
def dictionary (axis : List Nat) (r : Row A) : Row A :=
  r.filterMap fun e => (LabelIdentity.lookup axis e.1).map fun j => (j, e.2)

variable {axis : List Nat}

theorem binary_index (sorted : axis.Pairwise (· < ·)) :
    LabelIdentity.lookup axis = Sparse.remap axis := by
  funext x
  have unique := sorted.imp Nat.ne_of_lt
  apply Option.ext
  intro j
  rw [LabelIdentity.checked_lookup sorted, IndicatorRows.position unique,
    Sparse.column_remap _ unique]

theorem known_entries (sorted : axis.Pairwise (· < ·)) (row : Row A) :
    dictionary axis row = Sparse.project axis row := by
  induction row with
  | nil => rfl
  | cons e rest ih =>
    rw [dictionary, List.filterMap_cons, binary_index sorted]
    rw [dictionary, binary_index sorted] at ih
    cases h : Sparse.remap axis e.1 <;>
      simp [Sparse.project, Sparse.keep, Sparse.target, h] at ih ⊢ <;> exact ih

theorem dictionary_row (sorted : axis.Pairwise (· < ·)) (ordered : Ordered row)
    (hit : rows[i]? = some row) :
    let out := pack (rows.map (dictionary axis))
    ∃ r, read out i = some r ∧ Ordered r ∧ (∀ e ∈ r, e.1 < axis.length) ∧
      r.map (fun e => ((axis[e.1]?).getD 0, e.2)) = row.filter (fun e => axis.contains e.1) := by
  obtain ⟨bound, order, inverse⟩ := Sparse.sparse_columns _ _ sorted ordered
  exact ⟨_, by simp [read_packed, hit, known_entries sorted], order, bound, inverse⟩

theorem dictionary_cell (sorted : axis.Pairwise (· < ·)) (hit : rows[i]? = some row)
    (name : axis[j]? = some k) :
    (read (pack (rows.map (dictionary axis))) i).map (List.lookup j) = some (row.lookup k) := by
  simp [read_packed, hit, known_entries sorted, FeatureMask.projected_cell (sorted.imp Nat.ne_of_lt) name]

-- sort=False exposes first appearances. The native vocabulary is still
-- sorted, and the same gather must be applied to the names and the data.
def learned (train : List (Row A)) := DocumentCounts.keys (train.flatMap (·.map Prod.fst))

def columns (train : List (Row A)) :=
  (ParameterTable.keys train).map fun t => (LabelIdentity.lookup (learned train) t).getD 0

theorem dictionary_axes (train : List (Row A)) :
    (learned train).Pairwise (· < ·) ∧ (ParameterTable.keys train).Perm (learned train) := by
  obtain ⟨sorted, names⟩ := DocumentCounts.key_order (train.flatMap (·.map Prod.fst))
  refine ⟨sorted, (List.perm_ext_iff_of_nodup (ParameterTable.column_keys train).1
    (sorted.imp Nat.ne_of_lt)).mpr ?_⟩
  intro k
  rw [names, ParameterTable.keys, List.mem_eraseDups]

theorem column_permutation (train : List (Row A)) :
    (columns train).Perm (List.range (learned train).length) := by
  obtain ⟨sorted, perm⟩ := dictionary_axes train
  unfold columns
  apply (perm.map _).trans
  apply List.Perm.of_eq
  apply List.ext_getElem (by simp)
  intro i hi _
  have inside : i < (learned train).length := by simpa using hi
  have pos := (Sparse.column_remap _ (sorted.imp Nat.ne_of_lt) _ _).mpr
    (List.getElem?_eq_getElem inside)
  simp [binary_index sorted, pos]

theorem named_cell {train : List (Row A)} (slot : (ParameterTable.keys train)[j]? = some k)
    (hit : rows[i]? = some row) :
    ∃ p, (columns train)[j]? = some p ∧ (learned train)[p]? = some k ∧
      (read (pack (rows.map (dictionary (learned train)))) i).map (List.lookup p) =
        some (row.lookup k) := by
  obtain ⟨sorted, perm⟩ := dictionary_axes train
  obtain ⟨p, name⟩ := List.mem_iff_getElem?.mp (perm.subset (List.mem_of_getElem? slot))
  have pos := (Sparse.column_remap _ (sorted.imp Nat.ne_of_lt) _ _).mpr name
  exact ⟨p, by simp [columns, slot, binary_index sorted, pos], name, dictionary_cell sorted hit name⟩

end Dictionary

end FeatureRows
