import FeatureMask
import IndicatorRows

namespace MissingFlags

open IndicatorRows (Rows Canonical)
open SparseVariance (Row Ordered)
open FeatureMask (selected rank)

-- A row becomes a list of original missing positions, not a list of
-- imputed values. Missingness has already been decided for each cell.
-- In CSR only a stored none (NaN) is missing. No entry means zero.
def gaps (row : Row (Option Int)) :=
  (row.filter fun e => e.2.isNone).map Prod.fst

variable {width j k : Nat} {row : Row (Option Int)}

theorem stored_gap (ordered : Ordered row) (j : Nat) :
    j ∈ gaps row ↔ row.lookup j = some none := by
  have h := SparseVariance.stored_column [row] (by simpa) j
  have test := congrArg (fun xs => none ∈ xs) h
  simp [SparseVariance.stored, SparseVariance.column, List.mem_map] at test
  simpa [gaps, List.mem_map, and_comm] using test

theorem gap_order (ordered : Ordered row) (bounded : ∀ e ∈ row, e.1 < width) :
    Canonical width (gaps row) := by
  refine ⟨List.pairwise_map.mpr (ordered.filter _), ?_⟩
  intro i hi
  obtain ⟨e, he, rfl⟩ := List.mem_map.mp hi
  exact bounded _ (List.mem_filter.mp he).1

def keepFlag (train : Rows) (allCols : Bool) (j : Nat) :=
  allCols || train.flatten.contains j

def schema (width : Nat) (train : Rows) (allCols : Bool) :=
  selected width (keepFlag train allCols)

def sparseFit (width : Nat) (train : Rows) (allCols : Bool) :=
  if allCols then List.range width
  else (train.flatten.mergeSort (fun i j => decide (i ≤ j))).eraseDups

variable {train query : Rows} {allCols strict : Bool}

theorem sparse_schema (valid : ∀ j ∈ train.flatten, j < width) (allCols : Bool) :
    sparseFit width train allCols = schema width train allCols := by
  cases allCols
  · exact IndicatorRows.collect_columns _ valid
  · symm
    apply List.filter_eq_self.mpr
    simp [keepFlag]

theorem fitted_columns (width : Nat) (train : Rows) (allCols : Bool) :
    (schema width train allCols).Pairwise (· < ·) ∧
    ∀ j, j ∈ schema width train allCols ↔ j < width ∧ (allCols ∨ j ∈ train.flatten) := by
  exact ⟨(FeatureMask.retained_indices _ _).1, by simp [schema, selected, keepFlag]⟩

theorem same_schema (valid : ∀ j ∈ train.flatten, j < width)
    (other : ∀ j ∈ query.flatten, j < width) :
    schema width train false = schema width query false ↔
      ∀ j, j ∈ train.flatten ↔ j ∈ query.flatten := by
  constructor
  · intro eq j
    have h := (fitted_columns width train false).2 j
    rw [eq, (fitted_columns width query false).2] at h
    simp only [Bool.false_eq_true, false_or] at h
    exact ⟨fun hj => (h.mpr ⟨valid _ hj, hj⟩).2, fun hj => (h.mp ⟨other _ hj, hj⟩).2⟩
  · intro same
    apply List.filter_congr
    intro j _
    apply Bool.eq_iff_iff.mpr
    simp [keepFlag, same]

-- The imputer has observation counts from training. It selects flags
-- from those counts independently of which value columns it retains.
def observed (train : Rows) (j : Nat) := train.countP fun r => !r.contains j

theorem observed_count (data : List (Row (Option Int))) (ordered : ∀ r ∈ data, Ordered r) (j : Nat) :
    SparseVariance.count (SparseVariance.column data j) = observed (data.map gaps) j := by
  rw [(SparseVariance.observation_counts _).1]
  induction data with
  | nil => rfl
  | cons r data ih =>
    obtain ⟨first, tail⟩ := List.forall_mem_cons.mp ordered
    have count := ih tail
    simp [SparseVariance.observed, SparseVariance.column, observed] at count ⊢
    cases h : r.lookup j with
    | none => simp [count, stored_gap first, h]
    | some x => cases x <;> simp [count, stored_gap first, h]

theorem gap_count (train : Rows) (j : Nat) :
    observed train j < train.length ↔ j ∈ train.flatten := by
  have bound : observed train j ≤ train.length := List.countP_le_length
  rw [Nat.lt_iff_le_and_ne, and_iff_right bound]
  simp [observed, List.countP_eq_length, List.mem_flatten]

theorem counted_schema (width : Nat) (train : Rows) :
    selected width (fun j => decide (observed train j < train.length)) =
      schema width train false := by
  apply List.filter_congr
  intro j _
  simp [gap_count, keepFlag]

-- Connect the two native fit paths on the same CSR data. One uses
-- counts from the imputation statistics, the other sorts stored gaps.
theorem shared_schema (data : List (Row (Option Int))) (ordered : ∀ r ∈ data, Ordered r)
    (bounded : ∀ r ∈ data, ∀ e ∈ r, e.1 < width) :
    selected width (fun j => decide (SparseVariance.count (SparseVariance.column data j) <
      data.length)) = sparseFit width (data.map gaps) false := by
  have valid : ∀ j ∈ (data.map gaps).flatten, j < width := by
    intro j hj
    obtain ⟨xs, hxs, hit⟩ := List.mem_flatten.mp hj
    obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hxs
    exact (gap_order (ordered r hr) (bounded r hr)).2 j hit
  rw [sparse_schema valid, ← counted_schema]
  simp only [observed_count data ordered, List.length_map]

def retained (width : Nat) (train : Rows) (keepEmpty : Bool) :=
  selected width fun j => keepEmpty || decide (0 < observed train j)

theorem dropped_flag (nonempty : train ≠ []) (inside : j < width) {keepEmpty : Bool}
    (dropped : j ∉ retained width train keepEmpty) :
    (∀ r ∈ train, j ∈ r) ∧ j ∈ schema width train false := by
  have zero : observed train j = 0 := by
    simp [retained, selected, inside] at dropped
    exact dropped.2
  refine ⟨by simpa [observed, List.countP_eq_zero] using zero, ?_⟩
  exact ((fitted_columns _ _ _).2 j).mpr ⟨inside,
    Or.inr ((gap_count train j).mp (by rw [zero]; exact List.length_pos_iff.mpr nonempty))⟩

-- The strict mode checks every missing query position against the
-- stored schema. In particular there is no early return on zero width.
def accepts (ids : List Nat) (strict : Bool) (query : Rows) :=
  !strict || query.flatten.all (fun j => (LabelIdentity.lookup ids j).isSome)

theorem error_on_new (valid : ∀ j ∈ query.flatten, j < width) (train : Rows)
    (allCols strict : Bool) :
    accepts (schema width train allCols) strict query ↔
      ¬strict ∨ allCols ∨ query.flatten ⊆ train.flatten := by
  obtain ⟨order, mem⟩ := fitted_columns width train allCols
  have test (j : Nat) : (LabelIdentity.lookup (schema width train allCols) j).isSome ↔
      j < width ∧ (allCols ∨ j ∈ train.flatten) := by
    rw [LabelIdentity.checked_lookup order, ← mem]
    simp [Option.isSome_iff_ne_none]
  cases strict
  · simp [accepts]
  simp only [accepts, Bool.not_true, Bool.false_or, List.all_eq_true, test,
    not_true_eq_false, false_or]
  constructor
  · intro h
    by_cases all : allCols
    · exact .inl all
    · exact .inr fun _ hj => (h _ hj).2.resolve_left all
  · intro h j hj
    exact ⟨valid _ hj, h.imp_right fun sub => sub hj⟩

theorem split_acceptance (ids : List Nat) (strict : Bool) (a b : Rows) :
    accepts ids strict (a ++ b) = (accepts ids strict a && accepts ids strict b) := by
  cases strict <;> simp [accepts]

theorem empty_strict (query : Rows) :
    accepts [] true query ↔ ∀ r ∈ query, r = [] := by
  simp [accepts, LabelIdentity.lookup, List.all_eq_true, List.eq_nil_iff_forall_not_mem]

-- The same training rank must select the field for the output name,
-- appended value and separately exposed Boolean mask. Neither prefix
-- contains information about the missingness of a dropped field.
def flags (ids row : List Nat) := ids.map row.contains

-- On accepted rows, only changes outside the fitted axis can be invisible.
theorem same_flags (width : Nat) (train : Rows) (allCols : Bool) (xs ys : List Nat) :
    flags (schema width train allCols) xs = flags (schema width train allCols) ys ↔
      ∀ j, j < width → (allCols ∨ j ∈ train.flatten) → (j ∈ xs ↔ j ∈ ys) := by
  rw [flags, flags, List.map_eq_map_iff]
  have cell (j : Nat) : xs.contains j = ys.contains j ↔ (j ∈ xs ↔ j ∈ ys) := by
    rw [Bool.eq_iff_iff, List.contains_iff_mem, List.contains_iff_mem]
  simp only [(fitted_columns width train allCols).2, cell, and_imp]

theorem flag_slot {A B : Type} (inside : j < width) (selectedFlag : keepFlag train allCols j)
    (names : Nat → A) (valueNames : List A) (values : List B) (bit : Bool → B)
    (aligned : valueNames.length = values.length) (xs : List Nat) :
    let ids := schema width train allCols
    let i := rank (keepFlag train allCols) j
    let out := values.length + i
    (valueNames ++ ids.map names)[out]? = some (names j) ∧
      (values ++ (flags ids xs).map bit)[out]? = some (bit (xs.contains j)) ∧
      (flags ids xs)[i]? = some (xs.contains j) := by
  intro ids i out
  have hit : ids[i]? = some j := FeatureMask.compact_index inside selectedFlag
  rw [List.getElem?_append_right (show valueNames.length ≤ out by unfold out; omega),
    List.getElem?_append_right (show values.length ≤ out by unfold out; omega)]
  simp [out, aligned, flags, hit]

-- Emit in stored query order, shifting the compact positions past the
-- retained value block (base = 0 for the standalone indicator).
def emit (base : Nat) (ids xs : List Nat) :=
  (xs.filterMap (LabelIdentity.lookup ids)).map (base + ·)

variable {ids xs : List Nat}

theorem sparse_flag (order : ids.Pairwise (· < ·)) (queryOrder : xs.Pairwise (· < ·))
    (base k : Nat) :
    base + k ∈ emit base ids xs ↔ (flags ids xs)[k]? = some true := by
  rw [emit, IndicatorRows.ordered_hits order queryOrder]
  simp [flags, List.mem_map, List.mem_zipIdx_iff_getElem?, Option.map_eq_some_iff]

theorem full_width (valid : Canonical width ids) (full : ids.length = width)
    (inside : ∀ j ∈ xs, j < width) (base : Nat) :
    emit base ids xs = xs.map (base + ·) := by
  have same : ids = List.range width :=
    (Sparse.ordered_sublist valid.1 valid.2).eq_of_length (by simpa)
  subst ids
  induction xs with
  | nil => rfl
  | cons j xs ih =>
    obtain ⟨head, rest⟩ := List.forall_mem_cons.mp inside
    have hit := ClassColumns.ordered_slot List.pairwise_lt_range (List.getElem?_range head)
    have pos : LabelIdentity.lookup (List.range width) j = some j := by
      rw [LabelIdentity.lookup, LabelIdentity.binary_cut List.pairwise_lt_range, hit,
        List.getElem?_range head]
      simp
    simp [emit, pos] at ih ⊢
    exact ih rest

theorem joined_row {base : Nat} {values : List Nat} (earlier : Canonical base values)
    (order : ids.Pairwise (· < ·)) (queryOrder : xs.Pairwise (· < ·)) :
    Canonical (base + ids.length) (values ++ emit base ids xs) := by
  have increasing : (ids.zipIdx.map Prod.snd).Pairwise (· < ·) := by
    rw [List.zipIdx_map_snd, ← List.range_eq_range']
    exact List.pairwise_lt_range
  have sorted : (emit base ids xs).Pairwise (· < ·) := by
    rw [emit, IndicatorRows.ordered_hits order queryOrder]
    exact List.pairwise_map.mpr ((increasing.sublist (List.filter_sublist.map _)).imp
      fun lt => Nat.add_lt_add_left lt _)
  have bounds (p : Nat) (hp : p ∈ emit base ids xs) : base ≤ p ∧ p < base + ids.length := by
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hp
    have flag := (sparse_flag order queryOrder base i).mp (List.mem_map_of_mem hi)
    have lt := (List.getElem?_eq_some_iff.mp flag).choose
    exact ⟨Nat.le_add_right _ _, Nat.add_lt_add_left (by simpa [flags] using lt) _⟩
  refine ⟨List.pairwise_append.mpr ⟨earlier.1, sorted,
    fun a ha b hb => Nat.lt_of_lt_of_le (earlier.2 a ha) (bounds b hb).1⟩, ?_⟩
  intro p hp
  rcases List.mem_append.mp hp with h | h
  · exact Nat.lt_of_lt_of_le (earlier.2 p h) (Nat.le_add_right _ _)
  · exact (bounds p h).2

-- Adjacent CSR offsets recover the flag for the requested training
-- position. No read can observe the previous or next row's gaps.
theorem packed_flag (order : ids.Pairwise (· < ·)) (hit : ids[k]? = some j)
    {i : Nat} {data : List (List Nat × List Nat)} {values : List Nat}
    (atRow : data[i]? = some (values, xs)) (queryOrder : xs.Pairwise (· < ·))
    (base : Nat) (bound : ∀ p ∈ values, p < base) :
    let rows := data.map fun r => r.1 ++ emit base ids r.2
    ∃ out, IndicatorRows.read (IndicatorRows.pack rows) i = some out ∧
      (base + k ∈ out ↔ j ∈ xs) := by
  intro rows
  have no : base + k ∉ values := fun h => Nat.not_le_of_lt (bound _ h) (Nat.le_add_right _ _)
  refine ⟨values ++ emit base ids xs, by simp [rows, IndicatorRows.read_packed, atRow], ?_⟩
  simp [no, sparse_flag order queryOrder, flags, hit]

end MissingFlags
