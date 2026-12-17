import BranchLayout
import LabelIdentity
import Sparse

namespace IndicatorRows

open BranchLayout

-- The same append loop packs rows for label binarization, multilabel
-- targets, category blocks and bins. A row supplies *column positions*;
-- the loop records the new total even when it appends no positions.
abbrev Rows := List (List Nat)

structure Buffer where
  cols : List Nat
  ptr : List Nat

def push (b : Buffer) (xs : List Nat) : Buffer :=
  let cols := b.cols ++ xs
  ⟨cols, b.ptr ++ [cols.length]⟩

def pack (rows : Rows) := rows.foldl push ⟨[], [0]⟩

def read (b : Buffer) (i : Nat) : Option (List Nat) := do
  let lo ← b.ptr[i]?
  let hi ← b.ptr[i+1]?
  return (b.cols.drop lo).take (hi - lo)

-- The current length is already the last offset of the previous batch.
theorem append_rows (rows : Rows) (cols prev : List Nat) :
    rows.foldl push ⟨cols, prev ++ [cols.length]⟩ =
      ⟨cols ++ rows.flatten, prev ++ Sampling.offsets cols.length (widths rows)⟩ := by
  induction rows generalizing cols prev with
  | nil => simp [widths, Sampling.offsets]
  | cons xs rest ih =>
    rw [List.foldl_cons, push, ih]
    simp [widths, Sampling.offsets]

theorem packed (rows : Rows) :
    pack rows = ⟨rows.flatten, Sampling.offsets 0 (widths rows)⟩ := by
  simpa [pack] using append_rows rows [] []

theorem endpoints (rows : Rows) :
    (pack rows).ptr.length = rows.length + 1 ∧ (pack rows).ptr.head? = some 0 ∧
    (pack rows).ptr.getLast? = some (pack rows).cols.length := by
  simp [packed, Sampling.offsets, widths, List.length_flatten, List.sum_eq_foldl, List.getLast?_scanl]

theorem neighbors {rows : Rows} {i : Nat} {xs : List Nat} (hit : rows[i]? = some xs) :
    let lo := (rows.take i).flatten.length
    (pack rows).ptr[i]? = some lo ∧ (pack rows).ptr[i+1]? = some (lo + xs.length) := by
  have h := (List.getElem?_eq_some_iff.mp hit).choose
  rw [packed]
  dsimp only
  rw [boundary _ i (by simp [widths]; omega), boundary _ (i+1) (by simp [widths]; omega)]
  simp [start, widths, List.take_add_one, hit, List.length_flatten, List.map_take]

-- Reading past the last row is different from reading an empty row.
theorem read_packed (rows : Rows) (i : Nat) : read (pack rows) i = rows[i]? := by
  by_cases h : i < rows.length
  · have hit := List.getElem?_eq_getElem h
    rw [packed, read, hit]
    dsimp only
    rw [boundary _ i (by simp [widths]; omega), boundary _ (i+1) (by simpa [widths])]
    exact congrArg some (fitted_slice rfl hit)
  · have len := (endpoints rows).1
    simp [read, List.getElem?_eq_none (show (pack rows).ptr.length ≤ i+1 by omega),
      List.getElem?_eq_none (show rows.length ≤ i by omega)]

theorem packed_identity (a b : Rows) : pack a = pack b ↔ a = b := by
  refine ⟨fun eq => List.ext_getElem? fun i => ?_, congrArg pack⟩
  rw [← read_packed, ← read_packed b, eq]

-- Each caller must supply strict, in-range local positions. They need
-- not be ordered across row boundaries; the same class can occur again.
def Canonical (width : Nat) (xs : List Nat) :=
  xs.Pairwise (· < ·) ∧ ∀ j ∈ xs, j < width

theorem canonical_rows (rows : Rows) (width : Nat) :
    (∀ i xs, read (pack rows) i = some xs → Canonical width xs) ↔
      ∀ xs ∈ rows, xs.Sublist (List.range width) := by
  simp only [read_packed]
  constructor
  · intro valid xs hx
    obtain ⟨i, hit⟩ := List.mem_iff_getElem?.mp hx
    exact Sparse.ordered_sublist (valid i xs hit).1 (valid i xs hit).2
  · intro valid i xs hit
    have sub := valid xs (List.mem_of_getElem? hit)
    exact ⟨List.pairwise_lt_range.sublist sub, fun j hj => List.mem_range.mp (sub.subset hj)⟩

-- Within a multilabel row, omit misses and sort and deduplicate hits
-- before extending the shared column buffer.
variable {A : Type} [DecidableEq A] {keys row : List A} {rows : List (List A)} {i : Nat}

def active (keys row : List A) :=
  ((row.filterMap keys.idxOf?).mergeSort (fun i j => decide (i ≤ j))).eraseDups

def encode (keys : List A) (rows : List (List A)) := pack (rows.map (active keys))

def decode (keys : List A) (xs : List Nat) := xs.filterMap fun i => keys[i]?

theorem row_columns (distinct : keys.Nodup) (hit : rows[i]? = some row) :
    ∃ xs, read (encode keys rows) i = some xs ∧ Canonical keys.length xs ∧
      ∀ j, j ∈ xs ↔ ∃ x ∈ row, keys[j]? = some x := by
  obtain ⟨ordered, members⟩ := Selection.multilabel_columns keys row distinct
  refine ⟨active keys row, by simp [encode, read_packed, hit], ⟨ordered, ?_⟩, members⟩
  intro j hj
  obtain ⟨_, _, pos⟩ := (members j).mp hj
  exact (List.getElem?_eq_some_iff.mp pos).choose

theorem repeated_offset (distinct : keys.Nodup) (hit : rows[i]? = some row) :
    (encode keys rows).ptr[i]? = (encode keys rows).ptr[i+1]? ↔
      ∀ x ∈ row, x ∉ keys := by
  have found : (rows.map (active keys))[i]? = some (active keys row) := by simp [hit]
  obtain ⟨lo, hi⟩ := neighbors found
  rw [encode, lo, hi]
  simp only [Option.some.injEq, Nat.left_eq_add, List.length_eq_zero_iff,
    List.eq_nil_iff_forall_not_mem]
  have members := (Selection.multilabel_columns keys row distinct).2
  constructor
  · intro empty x hx known
    obtain ⟨j, pos⟩ := List.mem_iff_getElem?.mp known
    exact empty j ((members j).mpr ⟨x, hx, pos⟩)
  · intro absent j hj
    obtain ⟨x, hx, pos⟩ := (members j).mp hj
    exact absent x hx (List.mem_of_getElem? pos)

private theorem strict_eq {a b : List Nat} (sa : a.Pairwise (· < ·))
    (sb : b.Pairwise (· < ·)) (same : ∀ j, j ∈ a ↔ j ∈ b) : a = b := by
  have perm := (List.perm_ext_iff_of_nodup (sa.imp Nat.ne_of_lt) (sb.imp Nat.ne_of_lt)).mpr same
  exact perm.eq_of_pairwise (by intros; omega) sa sb

-- Independent dense specification: inspect each fitted key once in
-- column order, rather than looking up and sorting the query labels.
theorem dense_positions (distinct : keys.Nodup) (row : List A) :
    active keys row = (keys.zipIdx.filter (fun p => row.contains p.1)).map Prod.snd := by
  obtain ⟨ordered, members⟩ := Selection.multilabel_columns keys row distinct
  have axis : (keys.zipIdx.map Prod.snd).Pairwise (· < ·) := by
    rw [List.zipIdx_map_snd, ← List.range_eq_range']
    exact List.pairwise_lt_range
  apply strict_eq ordered (axis.sublist (List.filter_sublist.map _))
  intro j
  rw [members]
  simp [List.mem_map, List.mem_zipIdx_iff_getElem?, and_comm]

omit [DecidableEq A] in
private theorem decode_pairs (keys : List A) (ps : List (A × Nat))
    (valid : ps ⊆ keys.zipIdx) :
    decode keys (ps.map Prod.snd) = ps.map Prod.fst := by
  induction ps with
  | nil => rfl
  | cons p ps ih =>
    have hit := List.mem_zipIdx_iff_getElem?.mp (valid (by simp : p ∈ p :: ps))
    simp only [List.map_cons, decode, List.filterMap_cons, hit]
    exact congrArg (p.1 :: ·) (ih (fun _ h => valid (List.mem_cons_of_mem _ h)))

theorem inverse_row (distinct : keys.Nodup) (hit : rows[i]? = some row) :
    (read (encode keys rows) i).map (decode keys) = some (keys.filter row.contains) := by
  rw [encode, read_packed, List.getElem?_map, hit, Option.map_some, Option.map_some,
    dense_positions distinct, decode_pairs _ _ List.filter_sublist.subset]
  exact congrArg some ((List.filter_map (l := keys.zipIdx) (f := Prod.fst)
    (p := row.contains)).symm.trans (by rw [List.zipIdx_map_fst]))

-- Reverse direction: a caller may supply any strictly increasing row of
-- in-range positives. Decoding and encoding cannot change a single one.
theorem replay_row (distinct : keys.Nodup) {xs : List Nat} (valid : Canonical keys.length xs) :
    active keys (decode keys xs) = xs := by
  obtain ⟨ordered, members⟩ := Selection.multilabel_columns keys (decode keys xs) distinct
  apply strict_eq ordered valid.1
  intro j
  rw [members]
  constructor
  · rintro ⟨x, hx, pos⟩
    obtain ⟨k, hk, atK⟩ := List.mem_filterMap.mp hx
    obtain ⟨hj, ej⟩ := List.getElem?_eq_some_iff.mp pos
    obtain ⟨hk', ek⟩ := List.getElem?_eq_some_iff.mp atK
    rwa [distinct.getElem_inj.mp (ej.trans ek.symm)]
  · intro hj
    have pos := List.getElem?_eq_getElem (valid.2 j hj)
    exact ⟨_, List.mem_filterMap.mpr ⟨_, hj, pos⟩, pos⟩

theorem same_row (distinct : keys.Nodup) (a b : List A) :
    active keys a = active keys b ↔ ∀ x ∈ keys, x ∈ a ↔ x ∈ b := by
  obtain ⟨sa, ma⟩ := Selection.multilabel_columns keys a distinct
  obtain ⟨sb, mb⟩ := Selection.multilabel_columns keys b distinct
  constructor
  · intro eq x hx
    obtain ⟨j, hit⟩ := List.mem_iff_getElem?.mp hx
    have both : j ∈ active keys a ↔ j ∈ active keys b := by rw [eq]
    unfold active at both
    rw [ma, mb] at both
    simpa [hit] using both
  · intro same
    apply strict_eq sa sb
    intro j
    rw [ma, mb]
    exact exists_congr fun x => ⟨fun h => ⟨(same x (List.mem_of_getElem? h.2)).mp h.1, h.2⟩,
      fun h => ⟨(same x (List.mem_of_getElem? h.2)).mpr h.1, h.2⟩⟩

theorem same_batch (distinct : keys.Nodup) (a b : List (List A)) :
    encode keys a = encode keys b ↔
      a.length = b.length ∧ ∀ i (ha : i < a.length) (hb : i < b.length),
        ∀ x ∈ keys, x ∈ a[i] ↔ x ∈ b[i] := by
  rw [encode, encode, packed_identity]
  constructor
  · intro eq
    refine ⟨by simpa using congrArg List.length eq, ?_⟩
    intro i ha hb
    have h := congrArg (fun xs => xs[i]?) eq
    apply (same_row distinct _ _).mp
    simpa [List.getElem?_eq_getElem ha, List.getElem?_eq_getElem hb] using h
  · rintro ⟨len, eq⟩
    apply List.ext_getElem (by simpa)
    intro i ha hb
    rw [List.getElem_map, List.getElem_map, same_row distinct]
    exact eq i _ _

-- A declaration need not be in key order. Rank the *universe* of
-- labels (including unknowns) in one exact order as in LabelIdentity.
-- Sorting (key, original position) pairs models sorting the positions by
-- the keys they address. No stability assumption is needed.
abbrev Index := List (Nat × Nat)

def column (index : Index) (x : Nat) :=
  (LabelIdentity.lookup (index.map Prod.fst) x).bind (fun k => (index.map Prod.snd)[k]?)

variable {axis : List Nat} {index : Index}

theorem declaration_check (aligned : index.Perm axis.zipIdx)
    (sorted : (index.map Prod.fst).Pairwise (· ≤ ·)) :
    (index.map Prod.fst).Pairwise (· < ·) ↔ axis.Nodup := by
  have perm := aligned.map Prod.fst
  rw [List.zipIdx_map_fst] at perm
  rw [← perm.nodup_iff]
  exact ⟨fun h => h.imp Nat.ne_of_lt, fun h => (sorted.and h).imp fun p =>
    Nat.lt_of_le_of_ne p.1 p.2⟩

private theorem position {xs : List Nat} (unique : xs.Nodup) (x i : Nat) :
    xs.idxOf? x = some i ↔ xs[i]? = some x := by
  rw [List.idxOf?_eq_some_iff, List.getElem?_eq_some_iff]
  refine ⟨fun ⟨h, eq, _⟩ => ⟨h, eq⟩, ?_⟩
  rintro ⟨h, eq⟩
  exact ⟨h, eq, fun _ lt e => (Nat.ne_of_lt lt) (unique.getElem_inj.mp (e.trans eq.symm))⟩

-- Training gaps may arrive repeatedly in any row order. Sorting just
-- the stored positions and removing repetitions gives the same axis
-- as a dense left-to-right membership scan, without a width-sized mask.
theorem collect_columns {width : Nat} (xs : List Nat) (inside : ∀ j ∈ xs, j < width) :
    (xs.mergeSort (fun i j => decide (i ≤ j))).eraseDups =
      (List.range width).filter xs.contains := by
  have identity : xs.filterMap (List.range width).idxOf? = xs := by
    induction xs with
    | nil => rfl
    | cons j xs ih =>
      obtain ⟨head, rest⟩ := List.forall_mem_cons.mp inside
      rw [List.filterMap_cons, (position List.nodup_range _ _).mpr (List.getElem?_range head)]
      simp [ih rest]
  have sorted := (Selection.multilabel_columns (List.range width) xs List.nodup_range).1
  rw [identity] at sorted
  apply strict_eq sorted (List.pairwise_lt_range.filter _)
  intro j
  simp only [List.mem_eraseDups, List.mem_mergeSort, List.mem_filter, List.mem_range,
    List.contains_iff_mem]
  exact ⟨fun h => ⟨inside j h, h⟩, And.right⟩

-- When both the fitted axis and the query positions are strictly
-- increasing, the binary lookups can emit directly in query order.
theorem ordered_hits {xs : List Nat} (sorted : axis.Pairwise (· < ·))
    (query : xs.Pairwise (· < ·)) :
    xs.filterMap (LabelIdentity.lookup axis) =
      (axis.zipIdx.filter (fun p => xs.contains p.1)).map Prod.snd := by
  have unique := sorted.imp Nat.ne_of_lt
  rw [show LabelIdentity.lookup axis = axis.idxOf? from funext (LabelIdentity.checked_lookup sorted)]
  have ordered : (xs.filterMap axis.idxOf?).Pairwise (· < ·) := by
    apply List.pairwise_filterMap.mpr
    apply query.imp
    intro a b lt i hi j hj
    have ka := (position unique a i).mp hi
    have kb := (position unique b j).mp hj
    obtain ⟨inside, ai⟩ := List.getElem?_eq_some_iff.mp ka
    obtain ⟨bound, bj⟩ := List.getElem?_eq_some_iff.mp kb
    by_cases rev : j < i
    · have := sorted.rel_getElem_of_lt bound inside rev
      omega
    · have ne : i ≠ j := by
        rintro rfl
        exact (Nat.ne_of_lt lt) (Option.some.inj (ka.symm.trans kb))
      omega
  rw [← dense_positions unique]
  apply strict_eq ordered (Selection.multilabel_columns axis xs unique).1
  simp

theorem declared_column (aligned : index.Perm axis.zipIdx)
    (strict : (index.map Prod.fst).Pairwise (· < ·)) (x : Nat) :
    column index x = axis.idxOf? x := by
  have unique := (declaration_check aligned (strict.imp Nat.le_of_lt)).mp strict
  apply Option.ext
  intro j
  rw [column, LabelIdentity.checked_lookup strict, Option.bind_eq_some_iff, position unique,
    ← List.mem_zipIdx_iff_getElem? (x := (x,j)), ← aligned.mem_iff, List.mem_iff_getElem?]
  apply exists_congr
  intro k
  rw [position (strict.imp Nat.ne_of_lt), List.getElem?_map, List.getElem?_map]
  cases index[k]? <;> simp [Prod.ext_iff]

theorem declared_row (aligned : index.Perm axis.zipIdx)
    (strict : (index.map Prod.fst).Pairwise (· < ·)) (row : List Nat) :
    let ids := row.filterMap (column index)
    (ids.mergeSort (fun i j => decide (i ≤ j))).eraseDups =
      (axis.zipIdx.filter (fun p => row.contains p.1)).map Prod.snd := by
  rw [show column index = axis.idxOf? from funext (declared_column aligned strict)]
  exact dense_positions ((declaration_check aligned (strict.imp Nat.le_of_lt)).mp strict) row

-- The addresses change when the declaration is permuted, but the CSR
-- boundaries must be identical, even for a batch missing whole classes.
theorem permuted_boundaries (distinct : keys.Nodup) {other : List A}
    (same : keys.Perm other) (rows : List (List A)) :
    (encode keys rows).ptr = (encode other rows).ptr := by
  have count (ks r : List A) (h : ks.Nodup) :
      (active ks r).length = (ks.filter r.contains).length := by
    rw [dense_positions h, List.length_map]
    have eq := List.filter_map (l := ks.zipIdx) (f := Prod.fst) (p := r.contains)
    rw [List.zipIdx_map_fst] at eq
    rw [eq, List.length_map, Function.comp_def]
  have widthsEq : widths (rows.map (active keys)) = widths (rows.map (active other)) := by
    simp only [widths, List.map_map, List.map_eq_map_iff, Function.comp_def]
    intro r _
    rw [count keys r distinct, count other r (same.nodup_iff.mp distinct)]
    exact (same.filter _).length_eq
  simp [encode, packed, widthsEq]

-- A repeated *input label* contributes one position. A repeated
-- *coordinate in an inverse input* instead contributes the sum of its
-- values. Treat the finite real and imaginary parts as exact rationals.
abbrev Site := Nat × Nat
abbrev Entry := Site × Rat

def component (p : Site) (entries : List Entry) :=
  ((entries.filter (fun e => e.1 == p)).map Prod.snd).sum

theorem order_independent {a b : List Entry} (sorted : a.Perm b) (p : Site) :
    component p a = component p b := by
  unfold component
  rw [List.sum_eq_foldl, List.sum_eq_foldl]
  exact ((sorted.filter _).map _).foldl_eq' (by intros; grind) _

-- Consolidating one run at a time leaves the result at *every* site
-- unchanged. Storing zero for every later entry keeps the same shape.
theorem combine_run (p q : Site) (before after : List Entry) (x : Rat) (xs : List Rat) :
    component q (before ++ (x :: xs).map (p, ·) ++ after) =
    component q (before ++ (p, (x :: xs).sum) :: List.replicate xs.length (p, 0) ++ after) := by
  have zeros (n : Nat) : (List.replicate n (0 : Rat)).sum = 0 := by
    induction n with
    | zero => rfl
    | succ n ih => rw [List.replicate_succ, List.sum_cons, ih, Rat.add_zero]
  by_cases same : p = q
  · have keep : (xs.filter fun _ => true) = xs := List.filter_eq_self.mpr (by simp)
    simp [component, List.filter_map, Function.comp_def, same, keep, zeros, Rat.add_assoc,
      Rat.zero_add]
  · have drop : (xs.filter fun _ => p == q) = [] := List.filter_eq_nil_iff.mpr (by simp [same])
    simp [component, List.filter_map, Function.comp_def, same, drop]

def bit (real imag : Rat) : Option Bool :=
  if imag ≠ 0 then none else if real = 0 then some false else if real = 1 then some true else none

theorem accepted_bit (real imag : Rat) (b : Bool) :
    bit real imag = some b ↔ imag = 0 ∧ real = (if b then 1 else 0) := by
  unfold bit
  cases b <;> split <;> simp_all <;> grind

-- The fast path has no cancellation. Two positive entries at the
-- same coordinate are not interchangeable with one positive entry.
theorem bit_run (xs : List Bool) :
    bit (xs.map fun b => if b then (1 : Rat) else 0).sum 0 =
      match xs.countP id with
      | 0 => some false
      | 1 => some true
      | _ => none := by
  have total : (xs.map fun b => if b then (1 : Rat) else 0).sum = (xs.countP id : Rat) := by
    induction xs with
    | nil => simp
    | cons x xs ih => cases x <;> simp [ih, Rat.natCast_add, Rat.add_comm, Rat.add_zero]
  rw [total]
  cases xs.countP id with
  | zero => decide
  | succ n =>
    cases n with
    | zero => decide
    | succ n =>
      have nz : ((n+2 : Nat) : Rat) ≠ 0 := by exact_mod_cast (show n+2 ≠ 0 by omega)
      have ne : ((n+2 : Nat) : Rat) ≠ 1 := by exact_mod_cast (show n+2 ≠ 1 by omega)
      simp only [bit, ne_eq, not_true_eq_false, ↓reduceIte, nz, ne]

end IndicatorRows
