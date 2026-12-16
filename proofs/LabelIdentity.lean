import ClassColumns
import Selection

namespace LabelIdentity

open ClassColumns

-- Natural numbers are ranks in a common exact order on all the input
-- keys, including queries that did not occur in training. The coding
-- below is relative to the fitted vocabulary, not to the current batch.
variable {keys labels : List Nat}

theorem before_slot (ordered : keys.Pairwise (· < ·)) (x i : Nat) (hi : i < keys.length) :
    i < slot keys x ↔ keys[i] < x := by
  induction keys generalizing i with
  | nil => simp at hi
  | cons a rest ih =>
    obtain ⟨before, tail⟩ := List.pairwise_cons.mp ordered
    cases i with
    | zero => by_cases lt : a < x <;> simp [slot, lt]
    | succ i =>
      have inside : i < rest.length := by simpa using hi
      by_cases lt : a < x
      · simpa [slot, List.takeWhile_cons, lt] using ih tail i inside
      · have later := before _ (List.getElem_mem inside)
        have no : ¬rest[i] < x := by omega
        simp [slot, lt, no]

-- A half-open binary search. Only the left insertion point is needed;
-- it may be a gap, or the one-past-the-end index.
def lower (keys : List Nat) (x lo hi : Nat) : Nat :=
  if lo < hi then
    let mid := lo + (hi - lo) / 2
    if keys[mid]?.any (· < x) then lower keys x (mid+1) hi
    else lower keys x lo mid
  else lo
termination_by hi - lo
decreasing_by all_goals omega

theorem search_window (ordered : keys.Pairwise (· < ·)) (x lo hi : Nat)
    (left : lo ≤ slot keys x) (right : slot keys x ≤ hi) (bound : hi ≤ keys.length) :
    lower keys x lo hi = slot keys x := by
  rw [lower]
  split
  · let mid := lo + (hi - lo) / 2
    have valid : mid < keys.length := by unfold mid; omega
    have side := before_slot ordered x mid valid
    change (if keys[mid]?.any (· < x) then lower keys x (mid+1) hi
            else lower keys x lo mid) = slot keys x
    simp only [List.getElem?_eq_getElem valid, Option.any_some, decide_eq_true_eq, ← side]
    split
    · exact search_window ordered x (mid+1) hi (by omega) right bound
    · exact search_window ordered x lo mid left (by omega) (by omega)
  · omega
termination_by hi - lo
decreasing_by all_goals omega

theorem binary_cut (ordered : keys.Pairwise (· < ·)) (x : Nat) :
    lower keys x 0 keys.length = slot keys x :=
  search_window ordered x 0 _ (Nat.zero_le _) (List.takeWhile_prefix _).length_le (Nat.le_refl _)

def lookup (keys : List Nat) (x : Nat) : Option Nat :=
  let i := lower keys x 0 keys.length
  if keys[i]? = some x then some i else none

theorem checked_lookup (ordered : keys.Pairwise (· < ·)) (x : Nat) :
    lookup keys x = keys.idxOf? x := by
  simp only [lookup, binary_cut ordered, checked_slot ordered]
  cases hit : keys.idxOf? x with
  | none => simp [List.idxOf?_eq_none_iff.mp hit]
  | some i =>
    obtain ⟨hi, eq, _⟩ := List.idxOf?_eq_some_iff.mp hit
    have atKey := List.getElem?_eq_some_iff.mpr ⟨hi, eq⟩
    simp [List.mem_of_getElem? atKey, ordered_slot ordered atKey]

def encode (keys labels : List Nat) := labels.mapM (lookup keys)

-- In contrast to a probability-column scatter, any number of target
-- rows can name the same key. An unknown anywhere rejects the batch.
theorem batch_codes (ordered : keys.Pairwise (· < ·)) (ys : List Nat) :
    encode keys ys =
      if ∀ x ∈ ys, x ∈ keys then some (ys.map (slot keys)) else none := by
  unfold encode
  induction ys with
  | nil => simp
  | cons x xs ih =>
    rw [List.mapM_cons, ih]
    simp only [lookup, binary_cut ordered, checked_slot ordered, List.forall_mem_cons]
    split <;> split <;> simp_all

theorem batch_roundtrip (ordered : keys.Pairwise (· < ·)) (ys : List Nat) :
    ((encode keys ys).bind fun ids => ids.mapM fun i => keys[i]?) =
      if ∀ x ∈ ys, x ∈ keys then some ys else none := by
  rw [encode, show lookup keys = keys.idxOf? from funext (checked_lookup ordered)]
  exact Selection.label_roundtrip keys ys

theorem batch_append (keys first later : List Nat) :
    encode keys (first ++ later) = (do
      let a ← encode keys first
      let b ← encode keys later
      pure (a ++ b)) := by
  exact List.mapM_append

theorem slot_identity (ordered : keys.Pairwise (· < ·)) {a b : Nat}
    (ha : a ∈ keys) (hb : b ∈ keys) :
    slot keys a = slot keys b ↔ a = b := by
  have atA := (checked_slot ordered a).mpr ha
  have atB := (checked_slot ordered b).mpr hb
  constructor
  · intro same
    rw [same, atB] at atA
    exact Option.some.inj atA.symm
  · intro same
    rw [same]

theorem class_count (ordered : keys.Pairwise (· < ·)) (known : labels ⊆ keys)
    {x : Nat} (hx : x ∈ keys) :
    (labels.map (slot keys)).count (slot keys x) = labels.count x := by
  rw [List.count_eq_countP, List.countP_map, List.count_eq_countP]
  apply List.countP_congr
  intro a ha
  simpa using slot_identity ordered (known ha) hx

-- Both declarations have already undergone sorting and deduplication.
-- Equality of the entire arrays tests equality of the original key sets.
theorem same_declaration (ordered : keys.Pairwise (· < ·)) {declared : List Nat}
    (sorted : declared.Pairwise (· < ·)) :
    declared = keys ↔ ∀ x, x ∈ declared ↔ x ∈ keys := by
  constructor
  · intro same
    rw [same]
    simp
  · intro same
    exact List.Perm.eq_of_pairwise (fun a b _ _ ab ba => by omega) sorted ordered
      ((List.perm_ext_iff_of_nodup (sorted.imp Nat.ne_of_lt) (ordered.imp Nat.ne_of_lt)).mpr same)

-- Continuing a fitted model with a supplied declaration. Its original
-- storage is retained; only a valid batch can reach the update function.
def submit {S : Type} (step : S → List Nat → S) (state : S) (keys declared ys : List Nat) :=
  if declared = keys then ((encode keys ys).map (step state)).getD state else state

theorem continued_batch {S : Type} (step : S → List Nat → S) (state : S)
    (ordered : keys.Pairwise (· < ·)) {declared : List Nat} (sorted : declared.Pairwise (· < ·))
    (same : ∀ x, x ∈ declared ↔ x ∈ keys) (known : labels ⊆ keys) :
    submit step state keys declared labels = step state (labels.map (slot keys)) := by
  have all : ∀ x ∈ labels, x ∈ keys := fun _ h => known h
  rw [submit, ite_eq_left ((same_declaration ordered sorted).mpr same),
    batch_codes ordered, ite_eq_left all]
  rfl

theorem rejected_batch {S : Type} (step : S → List Nat → S) (state : S)
    (ordered : keys.Pairwise (· < ·)) (declared ys : List Nat)
    (bad : declared ≠ keys ∨ ∃ x ∈ ys, x ∉ keys) :
    submit step state keys declared ys = state := by
  rcases bad with different | ⟨x, row, missing⟩
  · simp [submit, different]
  · have no : ¬∀ x ∈ ys, x ∈ keys := fun h => missing (h _ row)
    simp [submit, batch_codes ordered, no]

-- Class predictions from an external estimator are signed mathematical
-- integers here. Neither Python's negative indexing nor a narrowing cast
-- is allowed to give an out-of-range value a meaning.
def readCode (keys : List Nat) (i : Int) :=
  if 0 ≤ i then keys[i.toNat]? else none

theorem valid_code (keys : List Nat) (i : Int) :
    (readCode keys i).isSome = true ↔ 0 ≤ i ∧ i < keys.length := by
  simp only [readCode, Option.isSome_iff_ne_none, ne_eq]
  split
  · rw [List.getElem?_eq_none_iff]
    omega
  · simp_all; omega

theorem decode_key (ordered : keys.Pairwise (· < ·)) (i : Int) (x : Nat) :
    readCode keys i = some x ↔ x ∈ keys ∧ i = (slot keys x : Int) := by
  constructor
  · unfold readCode
    split
    · intro hit
      exact ⟨List.mem_of_getElem? hit, by rw [ordered_slot ordered hit]; omega⟩
    · simp
  · rintro ⟨known, rfl⟩
    simpa [readCode] using (checked_slot ordered x).mpr known

theorem valid_codes (keys : List Nat) (ids : List Int) :
    (ids.mapM (readCode keys)).isSome = true ↔ ∀ i ∈ ids, 0 ≤ i ∧ i < keys.length := by
  induction ids with
  | nil => simp
  | cons i is ih =>
    have one := valid_code keys i
    rw [List.mapM_cons, List.forall_mem_cons, ← one, ← ih]
    cases readCode keys i <;> cases is.mapM (readCode keys) <;> simp

theorem decode_roundtrip (ordered : keys.Pairwise (· < ·)) {ids : List Int}
    (decoded : ids.mapM (readCode keys) = some labels) :
    labels ⊆ keys ∧ labels.map (fun x => (slot keys x : Int)) = ids := by
  induction ids generalizing labels with
  | nil =>
    simp at decoded
    simp [decoded]
  | cons i is ih =>
    rw [List.mapM_cons] at decoded
    cases first : readCode keys i with
    | none => simp [first] at decoded
    | some x =>
      cases rest : is.mapM (readCode keys) with
      | none => simp [first, rest] at decoded
      | some ys =>
        obtain ⟨known, same⟩ := ih rest
        obtain ⟨key, code⟩ := (decode_key ordered i x).mp first
        simp [first, rest] at decoded
        simp [← decoded, List.cons_subset, known, same, key, code]

end LabelIdentity
