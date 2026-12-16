import Streaming

namespace Sparse

-- Strict order and a width bound make a mask a sublist of the axis.
-- This applies both to input columns and to row IDs after transposition.
theorem ordered_sublist {columns : List Nat} {width : Nat}
    (sorted : columns.Pairwise (· < ·)) (bounded : ∀ j ∈ columns, j < width) :
    columns.Sublist (List.range width) := by
  let mask := (List.range width).filter columns.contains
  have perm : columns.Perm mask := by
    have distinct : columns.Nodup := sorted.imp Nat.ne_of_lt
    have unique : mask.Nodup := List.nodup_range.filter _
    apply (List.perm_ext_iff_of_nodup distinct unique).mpr
    intro j
    simp only [mask, List.mem_filter, List.mem_range, List.contains_iff_mem]
    exact ⟨fun h => ⟨bounded j h, h⟩, And.right⟩
  have eq : columns = mask :=
    perm.eq_of_pairwise (by intros; omega) sorted (List.pairwise_lt_range.filter _)
  rw [eq]
  exact List.filter_sublist

-- check_columns checks only the last index against the input width.
-- In particular the full-width shortcut really is the identity, not a
-- permutation of the columns or a selection with repeated indices.
theorem column_mask (columns : List Nat) (width last : Nat)
    (sorted : columns.Pairwise (· < ·)) (final : columns.getLast? = some last)
    (valid : last < width) :
    (∀ j ∈ columns, j < width) ∧ columns.length ≤ width ∧
      (columns.length = width → columns = List.range width) := by
  have bounded (j : Nat) (hj : j ∈ columns) : j < width := by
    obtain ⟨front, rfl⟩ := List.getLast?_eq_some_iff.mp final
    rcases List.mem_append.mp hj with h | h
    · exact Nat.lt_trans ((List.pairwise_append.mp sorted).2.2 j h last (by simp)) valid
    · simpa [List.mem_singleton.mp h] using valid
  have sub := ordered_sublist sorted bounded
  exact ⟨bounded, by simpa using sub.length_le, fun h => sub.eq_of_length (by simpa)⟩

-- Model the sentinel usize::MAX as none. Each (original, compact) pair
-- writes one slot of the initially empty table in select_columns.
def writeIndex (table : Nat → Option Nat) (entry : Nat × Nat) (j : Nat) :=
  if j = entry.1 then some entry.2 else table j

def remap (columns : List Nat) := columns.zipIdx.foldl writeIndex (fun _ => none)

private theorem writes (entries : List (Nat × Nat)) (table : Nat → Option Nat)
    (distinct : (entries.map Prod.fst).Nodup) (j i : Nat) :
    entries.foldl writeIndex table j = some i ↔
      (j, i) ∈ entries ∨ (j ∉ entries.map Prod.fst ∧ table j = some i) := by
  induction entries generalizing table with
  | nil => simp
  | cons e rest ih =>
    obtain ⟨a, b⟩ := e
    simp only [List.map_cons, List.nodup_cons] at distinct
    rw [List.foldl_cons, ih _ distinct.2]
    by_cases h : j = a <;> simp [writeIndex, h, distinct.1, eq_comm, or_comm]

-- Equivalence in both directions also excludes accidental writes to
-- discarded columns and indices outside the compact width.
theorem column_remap (columns : List Nat) (distinct : columns.Nodup) (j i : Nat) :
    remap columns j = some i ↔ columns[i]? = some j := by
  have nd : (columns.zipIdx.map Prod.fst).Nodup := by
    simpa only [List.zipIdx_map_fst] using distinct
  simpa [remap, List.mem_zipIdx_iff_getElem?] using writes columns.zipIdx (fun _ => none) nd j i

def keep (columns : List Nat) (j : Nat) := (remap columns j).isSome
def target (columns : List Nat) (j : Nat) := (remap columns j).getD 0

def project {α : Type} (columns : List Nat) (row : List (Nat × α)) :=
  (row.filter (fun e => keep columns e.1)).map (fun e => (target columns e.1, e.2))

-- Discharge the inverse assumption of sparse_projection_inverse using
-- the constructed table. The getD defaults are never read for kept entries.
theorem sparse_columns {α : Type} (columns : List Nat) (row : List (Nat × α))
    (sorted : columns.Pairwise (· < ·)) (ordered : row.Pairwise (fun a b => a.1 < b.1)) :
    let selected := project columns row
    (∀ e ∈ selected, e.1 < columns.length) ∧
    selected.Pairwise (fun a b => a.1 < b.1) ∧
    selected.map (fun e => ((columns[e.1]?).getD 0, e.2)) =
      row.filter (fun e => columns.contains e.1) := by
  have distinct : columns.Nodup := sorted.imp Nat.ne_of_lt
  have hit (j : Nat) (h : keep columns j) : columns[target columns j]? = some j := by
    apply (column_remap columns distinct _ _).mp
    obtain ⟨i, hi⟩ := Option.isSome_iff_exists.mp h
    simp [target, hi]
  have retained : keep columns = columns.contains := by
    funext j
    apply Bool.eq_iff_iff.mpr
    simp only [keep, Option.isSome_iff_exists, column_remap columns distinct,
      List.contains_iff_mem, List.mem_iff_getElem?]
  refine ⟨?_, ?_, ?_⟩
  · intro e he
    obtain ⟨a, ha, rfl⟩ := List.mem_map.mp he
    exact (List.getElem?_eq_some_iff.mp (hit a.1 (List.mem_filter.mp ha).2)).choose
  · apply List.pairwise_map.mpr
    apply (ordered.filter _).imp_of_mem
    intro a b ha hb lt
    obtain ⟨ia, ea⟩ := List.getElem?_eq_some_iff.mp (hit a.1 (List.mem_filter.mp ha).2)
    obtain ⟨ib, eb⟩ := List.getElem?_eq_some_iff.mp (hit b.1 (List.mem_filter.mp hb).2)
    change target columns a.1 < target columns b.1
    by_cases backwards : target columns b.1 < target columns a.1
    · have := sorted.rel_getElem_of_lt ib ia backwards
      omega
    · have ne : target columns a.1 ≠ target columns b.1 := by
        intro eq
        exact Nat.ne_of_lt lt (ea.symm.trans ((distinct.getElem_inj.mpr eq).trans eb))
      omega
  · have inverse (j : Nat) (h : keep columns j) : (columns[target columns j]?).getD 0 = j := by
      simp [hit j h]
    rw [← retained]
    exact Streaming.sparse_projection_inverse row (keep columns) (target columns)
      (fun i => (columns[i]?).getD 0) inverse

-- The first pass counts row by row, consulting only column IDs. The
-- second pass copies entries in one flat stream without reading offsets.
def advance {α : Type} (columns : List Nat) (count : Nat) (row : List (Nat × α)) :=
  count + row.countP (fun e => keep columns e.1)

private theorem count_rows {α : Type} (columns : List Nat) (rows : List (List (Nat × α)))
    (start : Nat) :
    rows.foldl (advance columns) start = start + (project columns rows.flatten).length := by
  induction rows generalizing start with
  | nil => simp [project]
  | cons row rest ih =>
    rw [List.foldl_cons, ih]
    simp [advance, project, List.countP_eq_length_filter, Nat.add_assoc]

-- Every adjacent pair of offsets delimits the projection of exactly
-- that row, even across consecutive empty rows. The final allocation
-- count is exact and cannot exceed the number of input entries.
theorem csr_offsets {α : Type} (columns : List Nat) (rows : List (List (Nat × α))) :
    let data := project columns rows.flatten
    let offsets := rows.scanl (advance columns) 0
    offsets.length = rows.length + 1 ∧ offsets[0]? = some 0 ∧
    offsets[rows.length]? = some data.length ∧ data.length ≤ rows.flatten.length ∧
    ∀ i (hi : i < rows.length), ∃ lo stop,
      offsets[i]? = some lo ∧ offsets[i+1]? = some stop ∧
      lo ≤ stop ∧ stop ≤ data.length ∧
      (data.drop lo).take (stop - lo) = project columns rows[i] := by
  intro data offsets
  have offset (i : Nat) (h : i ≤ rows.length) :
      offsets[i]? = some (project columns (rows.take i).flatten).length := by
    unfold offsets
    rw [List.getElem?_scanl, ite_eq_left h, count_rows, Nat.zero_add]
  refine ⟨by simp [offsets], List.getElem?_scanl_zero,
    by simpa [data] using offset rows.length (Nat.le_refl _), ?_, ?_⟩
  · unfold data project
    rw [List.length_map]
    exact List.length_filter_le _ _
  · intro i hi
    let before := project columns (rows.take i).flatten
    let row := project columns rows[i]
    let after := project columns (rows.drop (i+1)).flatten
    have packed : data = before ++ (row ++ after) := by
      have split := List.take_append_drop i rows
      rw [List.drop_eq_getElem_cons hi] at split
      simpa only [data, before, row, after, project, List.flatten_append, List.flatten_cons,
        List.filter_append, List.map_append] using
        congrArg (fun rs => project columns rs.flatten) split.symm
    refine ⟨before.length, before.length + row.length, offset i (Nat.le_of_lt hi), ?_,
      Nat.le_add_right _ _, ?_, ?_⟩
    · have next := offset (i+1) hi
      rw [List.take_succ_eq_append_getElem hi, List.flatten_append] at next
      simpa [project, before, row] using next
    · simp [packed]
    · rw [packed, List.drop_left, Nat.add_sub_cancel_left, List.take_left]

end Sparse
