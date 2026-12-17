import SparseVariance

namespace FeatureMask

open SparseVariance

-- A trained decision at each original position. Unknown scores can be
-- dropped without renumbering the remaining features or their names.
def selected (width : Nat) (keep : Nat → Bool) := (List.range width).filter keep
def rank (keep : Nat → Bool) (j : Nat) := (List.range j).countP keep

variable {A B : Type} {width i j : Nat} {keep : Nat → Bool} {ids : List Nat}

theorem retained_indices (width : Nat) (keep : Nat → Bool) :
    (selected width keep).Pairwise (· < ·) ∧
    (∀ j, j ∈ selected width keep ↔ j < width ∧ keep j) ∧
    (selected width keep = [] ↔ ∀ j < width, ¬keep j) := by
  refine ⟨List.pairwise_lt_range.filter _, ?_, ?_⟩
  · simp [selected]
  · simp [selected, List.filter_eq_nil_iff]

theorem compact_index (inside : j < width) (yes : keep j) :
    (selected width keep)[rank keep j]? = some j := by
  have bound : j < (List.range width).length := by simpa
  have split := List.take_append_drop j (List.range width)
  rw [List.take_range, Nat.min_eq_left (Nat.le_of_lt inside), List.drop_eq_getElem_cons bound,
    List.getElem_range] at split
  rw [selected, rank, List.countP_eq_length_filter, ← split, List.filter_append, List.filter_cons,
    ite_eq_left yes, List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero]

-- The count of *earlier* survivors is both the output position and the
-- entry written to the CSR remapping table. A discarded slot is untouched.
theorem mask_remap (width : Nat) (keep : Nat → Bool) (j : Nat) :
    Sparse.remap (selected width keep) j =
      if j < width ∧ keep j then some (rank keep j) else none := by
  obtain ⟨order,mem,_⟩ := retained_indices width keep
  have slot := Sparse.column_remap _ (order.imp Nat.ne_of_lt) j
  split
  next ok => exact (slot _).mpr (compact_index ok.1 ok.2)
  next miss =>
    cases h : Sparse.remap (selected width keep) j with
    | none => rfl
    | some k => exact (miss ((mem _).mp (List.mem_of_getElem? ((slot k).mp h)))).elim

theorem named_feature (inside : j < width) (yes : keep j) (names : Nat → A) (row : Nat → B) :
    let cols := selected width keep
    (cols.map names)[rank keep j]? = some (names j) ∧
      (cols.map row)[rank keep j]? = some (row j) := by
  simp [compact_index inside yes]

-- Measured mask: empty observations, strict comparisons, and a range
-- cap only at zero on complete columns. No exact scatter assumption.
def decisions (train : List (Row (Option Int))) (cut : Int) (measured : Nat → Int) (j : Nat) :=
  passes (column train j) cut (measured j)

theorem measured_mask (train : List (Row (Option Int))) (cut : Int) (measured : Nat → Int)
    (width j : Nat) :
    j ∈ selected width (decisions train cut measured) ↔
      j < width ∧ observed (column train j) ≠ [] ∧ cut < measured j ∧
        (cut = 0 → count (column train j) = train.length → Varies (observed (column train j))) := by
  rw [(retained_indices _ _).2.1, decisions, measured_test]
  simp [column]

-- At zero the exact model rejects a training table precisely when no
-- column has two unequal observed readings. Centers may differ by feature.
def zeroMask (train : List (Row (Option Int))) (centers : Nat → Int) (width : Nat) :=
  selected width fun j => exactTest (column train j) (centers j) 0 1

theorem zero_mask (train : List (Row (Option Int))) (centers : Nat → Int) (width : Nat) :
    let cols := zeroMask train centers width
    (∀ j, j ∈ cols ↔ j < width ∧ Varies (observed (column train j))) ∧
      (cols = [] ↔ ∀ j < width, ¬Varies (observed (column train j))) := by
  simp only [zeroMask, (retained_indices _ _).2.1, (retained_indices _ _).2.2, zero_test,
    iff_self, implies_true, and_self]

-- Compare lookups, not just dense values: absence is distinct from a
-- stored signed zero or a stored missing token. Payloads need no equality.
theorem projected_cell (unique : ids.Nodup) (hit : ids[i]? = some j) (row : Row A) :
    (Sparse.project ids row).lookup i = row.lookup j := by
  have dest := (Sparse.column_remap ids unique j i).mpr hit
  unfold Sparse.project
  induction row with
  | nil => rfl
  | cons e row ih =>
    obtain ⟨k,v⟩ := e
    by_cases same : j = k
    · subst k; simp [Sparse.keep, Sparse.target, dest]
    have miss : (j == k) = false := by simpa
    cases slot : Sparse.remap ids k with
    | none => simp [Sparse.keep, slot, List.lookup_cons, miss] at ih ⊢; exact ih
    | some p =>
      have other : (i == p) = false := by
        have pos := (Sparse.column_remap ids unique k p).mp slot
        by_cases eq : i = p
        · subst p; exact (same (Option.some.inj (hit.symm.trans pos))).elim
        · simpa
      simp only [List.filter_cons, Sparse.keep, slot, Option.isSome_some, ite_true, List.map_cons,
        Sparse.target, Option.getD_some, List.lookup_cons, other, miss] at ih ⊢
      exact ih

def dense (width : Nat) (zero : A) (row : Row A) :=
  (List.range width).map fun j => (row.lookup j).getD zero

theorem dense_projection (unique : ids.Nodup) (zero : A) (row : Row A) :
    dense ids.length zero (Sparse.project ids row) =
      ids.map (fun j => (row.lookup j).getD zero) := by
  apply List.ext_getElem?
  intro k
  by_cases ok : k < ids.length
  · have hit := List.getElem?_eq_getElem ok
    simp [dense, List.getElem?_range ok, hit, projected_cell unique hit]
  · rw [List.getElem?_eq_none (by simp [dense]; omega), List.getElem?_eq_none (by simp; omega)]

-- The worker may receive an empty block or only a short final block.
-- Every projected row keeps the *training* interpretation of position i.
theorem query_blocks (unique : ids.Nodup) (hit : ids[i]? = some j)
    (blocks : List (List (Row A))) :
    column (blocks.map (List.map (Sparse.project ids))).flatten i = column blocks.flatten j := by
  rw [← List.map_flatten]
  simp only [column, List.map_map, Function.comp_def, projected_cell unique hit]

-- Connect the exact training decision to a single position that works
-- for every future query, even when that feature is absent in every row.
theorem varying_column (train : List (Row (Option Int))) (centers : Nat → Int)
    (inside : j < width) :
    let cols := zeroMask train centers width
    Varies (observed (column train j)) ↔
      ∃ k, cols[k]? = some j ∧ ∀ blocks : List (List (Row A)),
        column (blocks.map (List.map (Sparse.project cols))).flatten k = column blocks.flatten j := by
  intro cols
  have test := (zero_mask train centers width).1 j
  have unique : cols.Nodup := (retained_indices _ _).1.imp Nat.ne_of_lt
  constructor
  · intro varies
    obtain ⟨k,hit⟩ := List.mem_iff_getElem?.mp (test.mpr ⟨inside, varies⟩)
    exact ⟨k,hit,query_blocks unique hit⟩
  · rintro ⟨_,hit,_⟩
    exact (test.mp (List.mem_of_getElem? hit)).2

-- Index into the actual flat buffer using the two adjacent offsets from
-- the count pass. Also check the restored entries in original positions.
theorem packed_row (width : Nat) (keep : Nat → Bool) (rows : List (Row A))
    (sorted : ∀ r ∈ rows, Ordered r) (i : Nat) (ok : i < rows.length) :
    let cols := selected width keep
    let offsets := rows.scanl (Sparse.advance cols) 0
    let data := Sparse.project cols rows.flatten
    ∃ lo stop, offsets[i]? = some lo ∧ offsets[i+1]? = some stop ∧
      lo ≤ stop ∧ stop ≤ data.length ∧
      let part := (data.drop lo).take (stop-lo)
      (∀ j, j < width → keep j → part.lookup (rank keep j) = rows[i].lookup j) ∧
      part.map (fun e => ((cols[e.1]?).getD 0,e.2)) =
        rows[i].filter (fun e => decide (e.1 < width) && keep e.1) := by
  intro cols offsets data
  obtain ⟨lo,stop,first,last,le,inside,part⟩ := (Sparse.csr_offsets cols rows).2.2.2.2 i ok
  refine ⟨lo,stop,first,last,le,inside,?_⟩
  obtain ⟨order,mem,_⟩ := retained_indices width keep
  simp only [data, part]
  refine ⟨fun _ valid yes => projected_cell (order.imp Nat.ne_of_lt) (compact_index valid yes) _, ?_⟩
  rw [(Sparse.sparse_columns cols rows[i] order (sorted _ (List.getElem_mem ok))).2.2]
  apply List.filter_congr
  intro e _
  apply Bool.eq_iff_iff.mpr
  simp [cols, mem]

-- Dense inverse_transform starts with zeros and writes one cell for
-- each pair in the fitted index / compact value zip.
def write (state : Nat → A) (e : Nat × A) (j : Nat) :=
  if j = e.1 then e.2 else state j

def restore (zero : A) (ids : List Nat) (row : List A) :=
  (ids.zip row).foldl write (fun _ => zero)

theorem dense_inverse (zero : A) (ids : List Nat) (row : Nat → A) (j : Nat) :
    restore zero ids (ids.map row) j = if j ∈ ids then row j else zero := by
  have loop (cols : List Nat) (init : Nat → A) :
      (cols.zip (cols.map row)).foldl write init j = if j ∈ cols then row j else init j := by
    induction cols generalizing init with
    | nil => simp
    | cons k ks ih =>
      rw [List.map_cons, List.zip_cons_cons, List.foldl_cons, ih]
      simp only [List.mem_cons, write]
      grind
  exact loop ids _

theorem reselect (zero : A) (unique : ids.Nodup) (row : List A) (shape : row.length = ids.length) :
    ids.map (restore zero ids row) = row := by
  have loop (cols : List Nat) (distinct : cols.Nodup) (values : List A)
      (same : values.length = cols.length) (init : Nat → A) :
      let result := (cols.zip values).foldl write init
      cols.map result = values ∧ ∀ j ∉ cols, result j = init j := by
    induction cols generalizing values init with
    | nil => simp_all
    | cons k ks ih =>
      obtain ⟨absent,rest⟩ := List.nodup_cons.mp distinct
      cases values with
      | nil => simp at same
      | cons v vs =>
        obtain ⟨tail,outside⟩ := ih rest vs (by simpa using same) (write init (k,v))
        simp only [List.zip_cons_cons, List.foldl_cons, List.map_cons, tail, outside k absent,
          List.cons.injEq, and_true]
        refine ⟨by simp [write], fun j hj => ?_⟩
        rw [outside j (by simp_all)]
        simp [write, show j ≠ k from by grind]
  exact (loop ids unique row shape (fun _ => zero)).1

end FeatureMask
