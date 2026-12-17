import FeatureRows
import TargetEncoding

namespace HashRows

open FeatureRows
open SparseVariance (Row)
open TargetEncoding (Run runs)

-- An ID stands for a contribution after hashing, before reduction.
-- It need not be unique. The caller supplies the bucket and payload.
-- In particular we make no distributional assumption about MurmurHash.
def order (key : Nat → Nat) (xs : List Nat) :=
  xs.mergeSort fun a b => decide (key a ≤ key b)

def hits (key : Nat → Nat) (xs : List Nat) (j : Nat) :=
  xs.filter fun x => key x == j

def groups (key : Nat → Nat) (xs : List Nat) := runs key (order key xs)

variable {A B : Type} {xs : List Nat} {docs : List (List Nat)} {i j width : Nat}
variable (key : Nat → Nat)

def buckets (reduce : List Nat → A) (xs : List Nat) : Row A :=
  (groups key xs).map fun g => (g.key, reduce g.rows)

theorem by_column (xs : List Nat) :
    (order key xs).Perm xs ∧ TargetEncoding.Sorted key (order key xs) := by
  refine ⟨List.mergeSort_perm .., ?_⟩
  have h := List.pairwise_mergeSort (le := fun a b => decide (key a ≤ key b))
    (by simp; omega) (by simp; omega) xs
  simpa [TargetEncoding.Sorted, order] using h

theorem stable_bucket (xs : List Nat) (j : Nat) :
    hits key (order key xs) j = hits key xs j := by
  apply Selection.stable_filter _ _ (by simp; omega) (by simp; omega)
  simp
  grind

-- Unlike a nonzero test, the run headers depend only on occupancy.
theorem occupied (reduce : List Nat → A) (xs : List Nat) (j : Nat) :
    j ∈ (buckets key reduce xs).map Prod.fst ↔ ∃ x ∈ xs, key x = j := by
  obtain ⟨perm, sorted⟩ := by_column key xs
  obtain ⟨flat, _, all⟩ := TargetEncoding.fold_runs _ _ sorted
  simp only [buckets, groups, List.map_map, Function.comp_def, List.mem_map]
  constructor
  · rintro ⟨g, hg, rfl⟩
    obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil _ (all g hg).1
    refine ⟨x, perm.subset ?_, (all g hg).2 _ hx⟩
    rw [← flat]
    exact List.mem_flatMap_of_mem hg hx
  · rintro ⟨x, hx, rfl⟩
    have mem := perm.mem_iff.mpr hx
    rw [← flat] at mem
    obtain ⟨g, hg, hx⟩ := List.mem_flatMap.mp mem
    exact ⟨g, hg, ((all g hg).2 x hx).symm⟩

theorem ordered (reduce : List Nat → A) (xs : List Nat) :
    ((buckets key reduce xs).map Prod.fst).Pairwise (· < ·) := by
  simpa only [buckets, groups, List.map_map, Function.comp_def] using
    (TargetEncoding.fold_runs _ _ (by_column key xs).2).2.1

theorem canonical (reduce : List Nat → A) (within : ∀ x ∈ xs, key x < width) :
    ((buckets key reduce xs).map Prod.fst).Sublist (List.range width) := by
  refine Sparse.ordered_sublist (ordered ..) ?_
  intro j hj
  obtain ⟨x, hx, rfl⟩ := (occupied ..).mp hj
  exact within x hx

-- The reducer may round after *each* addition. It sees the exact
-- subsequence for this bucket, not just the same multiset of terms.
theorem bucket (reduce : List Nat → A) (xs : List Nat) (j : Nat) :
    (buckets key reduce xs).lookup j =
      if hits key xs j = [] then none else some (reduce (hits key xs j)) := by
  split
  · next empty =>
    apply List.lookup_eq_none_iff.mpr
    intro e he
    apply bne_iff_ne.mpr
    intro eq
    obtain ⟨x, hx, inBucket⟩ := (occupied key reduce xs j).mp (eq.symm ▸ List.mem_map_of_mem he)
    have mem : x ∈ hits key xs j := by simp [hits, hx, inBucket]
    simp [empty] at mem
  · next nonempty =>
    obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil _ nonempty
    obtain ⟨inside, col⟩ := List.mem_filter.mp hx
    have eq := beq_iff_eq.mp col
    obtain ⟨perm, sorted⟩ := by_column key xs
    obtain ⟨left, g, right, split, atKey, _, part, _⟩ :=
      TargetEncoding.fold_complement _ _ sorted x (perm.mem_iff.mpr inside)
    have same : g.rows = hits key xs j := by
      rw [part, eq, ← stable_bucket key xs j]; rfl
    have unique := (ordered key reduce xs).imp Nat.ne_of_lt
    apply (ParameterTable.binding unique _ _).mpr
    exact List.mem_map.mpr ⟨g, by simp [groups, split], by simp [atKey, eq, same]⟩

theorem empty_iff (reduce : List Nat → A) (xs : List Nat) :
    buckets key reduce xs = [] ↔ xs = [] := by
  rw [← List.map_eq_nil_iff (f := Prod.fst)]
  simp only [List.eq_nil_iff_forall_not_mem, occupied]
  grind

-- A second zero test after casting can lose a stored slot even with
-- no cancellation. It is safe for the layout precisely if every hit
-- column has at least one surviving contribution.
theorem cast_layout [Zero B] [DecidableEq B] (cast : Nat → B) (reduce : List Nat → A)
    (xs : List Nat) :
    (buckets key reduce (xs.filter fun x => decide (cast x ≠ 0))).map Prod.fst =
      (buckets key reduce xs).map Prod.fst ↔
      ∀ x ∈ xs, ∃ y ∈ xs, key y = key x ∧ cast y ≠ 0 := by
  constructor
  · intro same x hx
    have col := (occupied key reduce xs (key x)).mpr ⟨x, hx, rfl⟩
    rw [← same, occupied] at col
    obtain ⟨y, hy, eq⟩ := col
    obtain ⟨mem, live⟩ := List.mem_filter.mp hy
    exact ⟨y, mem, eq, of_decide_eq_true live⟩
  · intro kept
    apply (LabelIdentity.same_declaration (ordered ..) (ordered ..)).mpr
    intro j
    rw [occupied, occupied]
    constructor
    · rintro ⟨x, hx, rfl⟩
      exact ⟨x, (List.mem_filter.mp hx).1, rfl⟩
    · rintro ⟨x, hx, rfl⟩
      obtain ⟨y, hy, eq, live⟩ := kept x hx
      exact ⟨y, List.mem_filter.mpr ⟨hy, decide_eq_true live⟩, eq⟩

-- FeatureHasher filters the raw input for zero *before* a signed
-- contribution is cast. A cast or reduction yielding zero still writes.
theorem pair_offsets (keep : Nat → Bool) (reduce : List Nat → A) (hit : docs[i]? = some xs) :
    let b := pack (docs.map fun r => buckets key reduce (r.filter keep))
    b.index.ptr[i]? = b.index.ptr[i+1]? ↔ ∀ x ∈ xs, keep x = false := by
  intro b
  have atRow : (docs.map fun r => buckets key reduce (r.filter keep))[i]? =
      some (buckets key reduce (xs.filter keep)) := by simp [hit]
  rw [same_boundary atRow, empty_iff]
  simp [List.filter_eq_nil_iff]

theorem stored_zero [Zero A] (reduce : List Nat → A) (hit : docs[i]? = some xs) (j : Nat) :
    (read (pack (docs.map (buckets key reduce))) i).bind (List.lookup j) = some 0 ↔
      hits key xs j ≠ [] ∧ reduce (hits key xs j) = 0 := by
  simp only [read_packed, List.getElem?_map, hit, Option.map_some, Option.bind_some, bucket]
  split <;> simp_all

section Values

variable (value : Nat → A) (step : A → A → A) (initial : A)

def total (xs : List Nat) := (xs.map value).foldl step initial

def scatter (xs : List Nat) :=
  xs.foldl (fun state x j => if key x = j then step (state j) (value x) else state j)
    (fun _ => initial)

theorem direct (xs : List Nat) (j : Nat) :
    scatter key value step initial xs j = total value step initial (hits key xs j) := by
  have go (ys : List Nat) (s : Nat → A) :
      ys.foldl (fun state x k => if key x = k then step (state k) (value x) else state k) s j =
        total value step (s j) (hits key ys j) := by
    induction ys generalizing s with
    | nil => rfl
    | cons x ys ih =>
      rw [List.foldl_cons, ih]
      by_cases eq : key x = j <;> simp [hits, total, eq]
  exact go xs (fun _ => initial)

theorem dense_cell (hit : docs[i]? = some xs) (j : Nat) :
    let r := buckets key (total value step initial)
    ((read (pack (docs.map r)) i).bind (List.lookup j)).getD initial =
      scatter key value step initial xs j := by
  simp only [read_packed, List.getElem?_map, hit, Option.map_some, Option.bind_some, bucket, direct]
  split
  · next empty => rw [empty]; rfl
  · rfl

end Values

section Text

-- Text windows all emit units. Keep the stored coordinate even when
-- equal numbers of positive and negative hits have cancelled exactly.
def signed (positive : Nat → Bool) (xs : List Nat) : Int :=
  (xs.map fun x => if positive x then (1 : Int) else -1).sum

def flags (row : Row A) : Row Int := row.map fun e => (e.1, 1)

theorem counts (positive : Nat → Bool) (xs : List Nat) :
    let p := xs.countP positive
    let n := xs.countP (fun x => !positive x)
    xs.length = p + n ∧ signed positive xs = (p : Int) - n := by
  induction xs with
  | nil => simp [signed]
  | cons x xs ih =>
    cases h : positive x <;> simp [signed, h] at ih ⊢ <;> omega

theorem cancelled (positive : Nat → Bool) (xs : List Nat) (j : Nat) :
    let group := hits key xs j
    (buckets key (signed positive) xs).lookup j = some 0 ↔
      group.countP positive = group.countP (fun x => !positive x) ∧ 0 < group.countP positive := by
  intro group
  have stat := counts positive group
  rw [bucket]
  change (if group = [] then none else some (signed positive group)) = _ ↔ _
  split
  · next empty => simp [empty]
  · next live =>
    have := List.length_pos_iff.mpr live
    rw [Option.some.injEq]
    omega

theorem presence (reduce : List Nat → A) (xs : List Nat) (j : Nat) :
    (flags (buckets key reduce xs)).lookup j =
      if hits key xs j = [] then none else some 1 := by
  have eq : flags (buckets key reduce xs) = buckets key (fun _ => (1 : Int)) xs := by
    simp [flags, buckets, Function.comp_def]
  rw [eq, bucket]

-- end_row returns exactly the suffix appended since the saved cursor.
-- A row-local operation may use the entire new slice to pick its scale.
def finish (adjust : List A → A → A) (row : Row A) :=
  row.map fun e => (e.1, adjust (row.map Prod.snd) e.2)

def close (adjust : List A → A → A) (b : Buffer A) (row : Row A) : Buffer A :=
  let pending := push b row
  let start := b.values.length
  let fresh := pending.values.drop start
  ⟨pending.index, pending.values.take start ++ fresh.map (adjust fresh)⟩

theorem suffix_only (adjust : List A → A → A) (b : Buffer A) (row : Row A) :
    close adjust b row = push b (finish adjust row) := by
  simp [close, push, finish, Function.comp_def]

theorem normalized (adjust : List A → A → A) (rows : List (Row A)) (i : Nat) :
    read (rows.foldl (close adjust) empty) i = rows[i]?.map (finish adjust) := by
  have eq : close adjust = fun b row => push b (finish adjust row) :=
    funext fun b => funext fun r => suffix_only adjust b r
  rw [eq, ← List.foldl_map]
  exact (read_packed _ _).trans List.getElem?_map

theorem same_offsets (adjust : List A → A → A) (rows : List (Row A)) :
    (pack (rows.map (finish adjust))).index = (pack rows).index := by
  simp [packed, finish, BranchLayout.widths, Function.comp_def]

theorem normalized_cell (adjust : List A → A → A) (reduce : List Nat → A)
    (hit : docs[i]? = some xs) (j : Nat) :
    let rows := docs.map (buckets key reduce)
    let values := (buckets key reduce xs).map Prod.snd
    (read (rows.foldl (close adjust) empty) i).bind (List.lookup j) =
      if hits key xs j = [] then none else some (adjust values (reduce (hits key xs j))) := by
  intro rows values
  have eq : finish adjust (buckets key reduce xs) =
      buckets key (fun ys => adjust values (reduce ys)) xs := by
    simp [finish, values, buckets, Function.comp_def]
  simp only [normalized, rows, List.getElem?_map, hit, Option.map_some, Option.bind_some, eq, bucket]

end Text

end HashRows
