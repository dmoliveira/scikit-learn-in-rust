import IndicatorRows
import SparseVariance

namespace DocumentCounts

open SparseVariance (Row Ordered)
open IndicatorRows (Rows)

-- A document is the stream *after* tokenization. Give all tokens, even
-- unknown query words, ranks in the same exact order. A map enumerates
-- the keys it has seen once each, in order. Its values count every visit.
def keys (xs : List Nat) := (xs.mergeSort (fun a b => decide (a ≤ b))).eraseDups
def bump (counts : Nat → Nat) (x k : Nat) :=
  if x = k then counts k + 1 else counts k
def tally (xs : List Nat) := xs.foldl bump (fun _ => 0)

theorem key_order (xs : List Nat) : (keys xs).Pairwise (· < ·) ∧
    ∀ t, t ∈ keys xs ↔ t ∈ xs := by
  refine ⟨?_, by simp [keys]⟩
  by_cases empty : xs = []
  · subst xs; simp [keys]
  have bound : ∀ k ∈ xs, k < xs.max empty + 1 :=
    fun _ h => Nat.lt_succ_of_le (List.le_max_of_mem h)
  rw [keys, IndicatorRows.collect_columns xs bound]
  exact List.pairwise_lt_range.filter _

private theorem accumulated (xs : List Nat) (start : Nat → Nat) (k : Nat) :
    xs.foldl bump start k = start k + xs.count k := by
  induction xs generalizing start with
  | nil => simp
  | cons x xs ih =>
    rw [List.foldl_cons, ih, List.count_cons]
    by_cases h : x = k <;> simp [bump, h] <;> omega

theorem term_count (doc : List Nat) (t : Nat) : tally doc t = doc.count t := by
  simp [tally, accumulated]

-- The outer map is updated from the per-document keys, never directly
-- from the token stream. An empty document still contributes to n.
def visits (docs : Rows) := (docs.map keys).flatten
def vocabulary (docs : Rows) := keys (visits docs)
def frequency (docs : Rows) (t : Nat) := docs.countP (fun doc => doc.contains t)

private theorem unique_count {xs : List Nat} (unique : xs.Nodup) (t : Nat) :
    xs.count t = if t ∈ xs then 1 else 0 := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    obtain ⟨fresh, tail⟩ := List.nodup_cons.mp unique
    by_cases h : x = t
    · subst x; simp [List.count_eq_zero.mpr fresh]
    · simp [List.count_cons_of_ne h, ih tail, Ne.symm h]

theorem document_frequency (docs : Rows) (t : Nat) :
    tally (visits docs) t = frequency docs t := by
  rw [term_count]
  induction docs with
  | nil => rfl
  | cons doc docs ih =>
    have one := unique_count ((key_order doc).1.imp Nat.ne_of_lt) t
    simp only [visits, frequency] at ih ⊢
    simp only [List.map_cons, List.flatten_cons, List.count_append, ih, one, (key_order doc).2,
      List.countP_cons, List.contains_iff_mem, Nat.add_comm]

theorem learned_terms (docs : Rows) :
    (vocabulary docs).Pairwise (· < ·) ∧
    (∀ t, t ∈ vocabulary docs ↔ 0 < frequency docs t) ∧
    (vocabulary docs = [] ↔ ∀ doc ∈ docs, doc = []) := by
  have mem (t : Nat) : t ∈ vocabulary docs ↔ 0 < frequency docs t := by
    rw [vocabulary, (key_order _).2, ← document_frequency, term_count, List.count_pos_iff]
  refine ⟨(key_order _).1, mem, ?_⟩
  simp [List.eq_nil_iff_forall_not_mem, mem, frequency, List.countP_pos_iff]
  exact ⟨fun h doc hd t => h t doc hd, fun h t doc hd => h doc hd t⟩

-- The raw total agrees with the number of documents containing t
-- exactly when no individual document has a repeated t.
theorem repetition_gap (docs : Rows) (t : Nat) :
    frequency docs t ≤ docs.flatten.count t ∧
    (frequency docs t = docs.flatten.count t ↔ ∀ doc ∈ docs, doc.count t ≤ 1) := by
  induction docs with
  | nil => simp [frequency]
  | cons doc docs ih =>
    unfold frequency at *
    simp only [List.flatten_cons, List.count_append, List.countP_cons, List.contains_iff_mem,
      List.forall_mem_cons, ← ih.2]
    by_cases h : t ∈ doc
    · have := List.count_pos_iff.mpr h
      rw [ite_eq_left h]; omega
    · rw [ite_eq_right h, List.count_eq_zero.mpr h]; omega

-- Walk just the ordered distinct query keys, binary-search the saved
-- vocabulary and emit each successful position with its original count.
def encode (axis doc : List Nat) : Row Nat :=
  (keys doc).filterMap fun t => (LabelIdentity.lookup axis t).map (fun j => (j, tally doc t))

variable {axis doc : List Nat} {i j t : Nat} {docs : Rows}

theorem count_columns (sorted : axis.Pairwise (· < ·)) (doc : List Nat) :
    (encode axis doc).map Prod.fst = IndicatorRows.active axis doc := by
  have forget (xs : List Nat) :
      (xs.filterMap (fun t => (LabelIdentity.lookup axis t).map (fun j => (j, tally doc t)))).map
        Prod.fst = xs.filterMap (LabelIdentity.lookup axis) := by
    induction xs with
    | nil => rfl
    | cons t xs ih => cases h : LabelIdentity.lookup axis t <;> simp [h, ih]
  rw [encode, forget, IndicatorRows.ordered_hits sorted (key_order doc).1,
    IndicatorRows.dense_positions (sorted.imp Nat.ne_of_lt)]
  apply congrArg (List.map Prod.snd)
  apply List.filter_congr
  intro p _
  rw [Bool.eq_iff_iff, List.contains_iff_mem, List.contains_iff_mem, (key_order doc).2]

theorem ordered_counts (sorted : axis.Pairwise (· < ·)) (doc : List Nat) :
    Ordered (encode axis doc) ∧ ∀ e ∈ encode axis doc, e.1 < axis.length ∧ 0 < e.2 := by
  constructor
  · apply (List.pairwise_map (f := Prod.fst) (R := fun a b : Nat => a < b)).mp
    rw [count_columns sorted]
    exact (Selection.multilabel_columns _ _ (sorted.imp Nat.ne_of_lt)).1
  · intro e he
    obtain ⟨x, hx, h⟩ := List.mem_filterMap.mp he
    obtain ⟨k, hk, rfl⟩ := Option.map_eq_some_iff.mp h
    rw [LabelIdentity.checked_lookup sorted] at hk
    exact ⟨(List.idxOf?_eq_some_iff.mp hk).choose,
      by simpa [term_count, List.count_pos_iff] using (key_order doc).2 x |>.mp hx⟩

theorem count_slot (sorted : axis.Pairwise (· < ·)) (hit : axis[j]? = some t)
    (doc : List Nat) :
    (encode axis doc).lookup j = if t ∈ doc then some (doc.count t) else none := by
  have entry (v : Nat) : (j,v) ∈ encode axis doc ↔ (encode axis doc).lookup j = some v := by
    have h := SparseVariance.stored_column [encode axis doc]
      (by simpa using (ordered_counts sorted doc).1) j
    have test := congrArg (fun xs => v ∈ xs) h
    simpa [SparseVariance.stored, SparseVariance.column, List.mem_map] using test
  have find (x : Nat) : LabelIdentity.lookup axis x = some j ↔ x = t := by
    constructor
    · intro found
      rw [LabelIdentity.checked_lookup sorted] at found
      obtain ⟨inside, eq, _⟩ := List.idxOf?_eq_some_iff.mp found
      exact Option.some.inj ((List.getElem?_eq_some_iff.mpr ⟨inside, eq⟩).symm.trans hit)
    · rintro rfl
      rw [LabelIdentity.lookup, LabelIdentity.binary_cut sorted, ClassColumns.ordered_slot sorted hit]
      simp [hit]
  apply Option.ext
  intro v
  rw [← entry]
  have cell (x : Nat) :
      (LabelIdentity.lookup axis x).map (fun k => (k, tally doc x)) = some (j,v) ↔
        x = t ∧ doc.count x = v := by
    rw [← find, term_count]
    cases LabelIdentity.lookup axis x <;> simp
  simp only [encode, List.mem_filterMap, cell, (key_order doc).2]
  constructor
  · rintro ⟨_, h, rfl, rfl⟩
    simp [h]
  · split
    · next h => exact fun eq => ⟨t, h, rfl, Option.some.inj eq⟩
    · simp

theorem dense_counts (sorted : axis.Pairwise (· < ·)) (doc : List Nat) :
    (List.range axis.length).map (fun j => ((encode axis doc).lookup j).getD 0) =
      axis.map (fun t => doc.count t) := by
  apply List.ext_getElem (by simp)
  intro j hj _
  have bound : j < axis.length := by simpa using hj
  simp [count_slot sorted (List.getElem?_eq_getElem bound)]
  split
  · rfl
  · next h => exact (List.count_eq_zero.mpr h).symm

def packed (axis : List Nat) (docs : Rows) :=
  IndicatorRows.pack (docs.map fun doc => (encode axis doc).map Prod.fst)

-- A single indptr indexes two arrays. The offsets built from column
-- IDs also delimit the corresponding counts, including around empty rows.
theorem packed_counts (axis : List Nat) (atRow : docs[i]? = some doc) :
    let buf := packed axis docs
    let values := (docs.map fun d => (encode axis d).map Prod.snd).flatten
    let counts : IndicatorRows.Buffer := ⟨values, buf.ptr⟩
    (do
      let js ← IndicatorRows.read buf i
      let ns ← IndicatorRows.read counts i
      return js.zip ns) = some (encode axis doc) := by
  intro buf values counts
  have aligned : counts = IndicatorRows.pack
      (docs.map fun d => (encode axis d).map Prod.snd) := by
    simp [counts, values, buf, packed, IndicatorRows.packed, BranchLayout.widths,
      List.map_map, Function.comp_def]
  rw [aligned]
  simp [buf, packed, IndicatorRows.read_packed, atRow]
  exact (List.zip_of_prod rfl rfl).symm

theorem empty_document (sorted : axis.Pairwise (· < ·)) (atRow : docs[i]? = some doc) :
    let buf := packed axis docs
    (buf.ptr[i]? = buf.ptr[i+1]? ↔ ∀ x ∈ doc, x ∉ axis) ∧
      buf.ptr.length = docs.length + 1 := by
  simp only [packed, count_columns sorted]
  exact ⟨IndicatorRows.repeated_offset (sorted.imp Nat.ne_of_lt) atRow,
    by simp [(IndicatorRows.endpoints _).1]⟩

-- TfidfTransformer counts nonzero *logical* cells. Its sparse path
-- streams stored entries without consulting the row offsets. Canonical
-- rows matter: two entries for one coordinate could count twice.
variable {A : Type} [Zero A] [DecidableEq A]

def observe (_ : Nat) (n : Nat) (v : A) := if v = 0 then n else n+1
def sparseDf (rows : List (Row A)) :=
  rows.flatten.foldl (SparseVariance.update observe) (fun _ => 0)

theorem sparse_frequency (rows : List (Row A)) (ordered : ∀ r ∈ rows, Ordered r) (j : Nat) :
    sparseDf rows j = rows.countP (fun r => (r.lookup j).getD 0 != 0) := by
  have scan := SparseVariance.column_scan [rows] (by simpa using ordered)
    observe (fun _ => 0) j
  simp only [List.flatten_singleton, List.foldl_cons, List.foldl_nil] at scan
  rw [sparseDf, scan]
  have count (xs : List A) (n : Nat) :
      xs.foldl (observe j) n = n + xs.countP (· != 0) := by
    induction xs generalizing n with
    | nil => simp
    | cons x xs ih =>
      rw [List.foldl_cons, ih, List.countP_cons]
      by_cases h : x = 0 <;> simp [observe, h] <;> omega
  rw [count, Nat.zero_add, SparseVariance.stored, List.countP_filterMap,
    SparseVariance.column, List.countP_map]
  apply List.countP_congr
  intro r _
  cases h : r.lookup j <;> simp [h]

theorem counted_frequency (sorted : axis.Pairwise (· < ·)) (hit : axis[j]? = some t)
    (docs : Rows) :
    sparseDf (docs.map (encode axis)) j = frequency docs t := by
  have ordered : ∀ r ∈ docs.map (encode axis), Ordered r := by
    intro r hr
    obtain ⟨doc, _, rfl⟩ := List.mem_map.mp hr
    exact (ordered_counts sorted doc).1
  rw [sparse_frequency _ ordered, List.countP_map, frequency]
  apply List.countP_congr
  intro doc _
  by_cases h : t ∈ doc <;> simp [count_slot sorted hit, h, List.count_eq_zero]

-- The list of arguments supplied to the weighting function agrees
-- pointwise and in order. Do not assume that logs or norms are exact.
theorem same_weights {B : Type} (weight : Nat → Nat → B) (docs : Rows) :
    let axis := vocabulary docs
    let rows := docs.map (encode axis)
    (List.range axis.length).map (fun j => weight rows.length (sparseDf rows j)) =
      axis.map (fun t => weight docs.length (tally (visits docs) t)) := by
  intro axis rows
  apply List.ext_getElem (by simp)
  intro j hj _
  have bound : j < axis.length := by simpa using hj
  have agree := counted_frequency (learned_terms docs).1 (List.getElem?_eq_getElem bound) docs
  simp [rows, axis, agree, document_frequency]

theorem frequency_bounds (docs : Rows) (t : Nat) (smooth : Bool) :
    let d := frequency docs t + smooth.toNat
    d ≤ docs.length + smooth.toNat ∧ (0 < d ↔ smooth ∨ t ∈ vocabulary docs) := by
  have le : frequency docs t ≤ docs.length := List.countP_le_length
  cases smooth <;> simp [(learned_terms docs).2.1, le]

theorem unseen_column (rows : List (Row A)) (ordered : ∀ r ∈ rows, Ordered r)
    (j : Nat) (smooth : Bool) :
    sparseDf rows j + smooth.toNat = 0 ↔
      smooth = false ∧ ∀ r ∈ rows, (r.lookup j).getD 0 = 0 := by
  rw [sparse_frequency _ ordered]
  cases smooth <;> simp [List.countP_eq_zero]

-- A blank training document makes each learned term rarer. In contrast,
-- inserting extra occurrences into a document containing it cannot change df.
theorem blank_training (docs : Rows) {t : Nat} (known : t ∈ vocabulary docs)
    (smooth : Bool) :
    let more := docs ++ [[]]
    let d := frequency docs t + smooth.toNat
    vocabulary more = vocabulary docs ∧ frequency more t = frequency docs t ∧
      (docs.length + smooth.toNat) * d < (more.length + smooth.toNat) * d := by
  have positive := (frequency_bounds docs t smooth).2.mpr (.inr known)
  refine ⟨by simp [vocabulary, visits, keys], by simp [frequency], ?_⟩
  exact Nat.mul_lt_mul_of_pos_right (by simp) positive

theorem repeated_word (before after : Rows) (doc extra : List Nat) (t : Nat)
    (present : t ∈ doc) :
    frequency (before ++ (doc ++ extra) :: after) t =
      frequency (before ++ doc :: after) t ∧
    tally (doc ++ extra) t = tally doc t + extra.count t := by
  simp [frequency, present, term_count, List.count_append]

-- The Python sparse boundary may receive multiple contributions at
-- the same cell. The fast integral guard covers every partial sum of
-- any run in any reduction order, including mixed signs. The bound is
-- the last consecutive integer representable in binary64.
theorem integral_budget {data order group : List Int}
    (small : ∀ x ∈ data, x.natAbs ≤ 2^53 / max 1 data.length)
    (reordered : order.Perm data) (chosen : group.Sublist order) :
    group.sum.natAbs ≤ 2^53 := by
  let n := max 1 data.length
  have count : group.length ≤ n := by
    have := chosen.length_le
    rw [reordered.length_eq] at this
    exact Nat.le_trans this (Nat.le_max_right _ _)
  have cost (xs : List Int) (sub : xs ⊆ data) :
      xs.sum.natAbs ≤ xs.length * (2^53 / n) := by
    induction xs with
    | nil => simp
    | cons x xs ih =>
      rw [List.sum_cons, List.length_cons, Nat.succ_mul, Nat.add_comm]
      exact Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add
        (small x (sub (by simp))) (ih fun _ h => sub (List.mem_cons_of_mem _ h)))
  exact Nat.le_trans (cost group (fun _ h => reordered.mem_iff.mp (chosen.subset h)))
    (Nat.le_trans (Nat.mul_le_mul_right _ count) (Nat.mul_div_le _ _))

-- For the general path, canonicalizing a duplicate run must preserve
-- both rejection of negative totals and the decision to increment df.
-- Assume the final storage conversion preserves sign and zero.
open IndicatorRows (Entry Site component)

def contribution (xs : List Entry) (p : Site) :=
  let total := component p xs
  if total < 0 then none else some (decide (total ≠ 0))

theorem duplicate_frequency {input : List Entry} (p : Site) (before after : List Entry)
    (x : Rat) (xs : List Rat)
    (sorted : input.Perm (before ++ (x :: xs).map (p, ·) ++ after)) (q : Site) :
    contribution input q =
      contribution (before ++ (p, (x :: xs).sum) :: List.replicate xs.length (p, 0) ++ after) q := by
  rw [contribution, IndicatorRows.order_independent sorted, IndicatorRows.combine_run]
  rfl

end DocumentCounts
