import ClassColumns
import Selection

namespace LabelIdentity

open ClassColumns

-- Natural numbers are ranks in a common exact order on all the input
-- keys, including queries that did not occur in training. The coding
-- below is relative to the fitted vocabulary, not to the current batch.
variable {keys labels : List Nat}

-- The search itself also works on repeated response values. Uniqueness
-- is needed later when a position must identify a particular class.
theorem before_slot (ordered : keys.Pairwise (· ≤ ·)) (x i : Nat) (hi : i < keys.length) :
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

theorem search_window (ordered : keys.Pairwise (· ≤ ·)) (x lo hi : Nat)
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
  search_window (ordered.imp Nat.le_of_lt) x 0 _ (Nat.zero_le _)
    (List.takeWhile_prefix _).length_le (Nat.le_refl _)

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

-- The three built-in threshold scorers depend only on these integer
-- statistics. Inputs are paired in row order after checking equal lengths.
def hits (ys ps : List Nat) := (ys.zip ps).countP fun r => r.1 == r.2

theorem faithful_hits (f : Nat → Nat) (keys : List Nat) :
    (∀ ys ps : List Nat, ys ⊆ keys → ps ⊆ keys → hits (ys.map f) (ps.map f) = hits ys ps) ↔
    ∀ a ∈ keys, ∀ b ∈ keys, f a = f b → a = b := by
  constructor
  · intro same a ha b hb eq
    have one := same [a] [b] (by simpa) (by simpa)
    by_cases sameKey : a = b
    · exact sameKey
    · simp [hits, eq, sameKey] at one
  · intro faithful ys ps actual predicted
    rw [hits, List.zip_map, List.countP_map, hits]
    apply List.countP_congr
    rintro ⟨a, b⟩ row
    obtain ⟨ha, hb⟩ := List.of_mem_zip row
    simpa using (show f a = f b ↔ a = b from
      ⟨faithful a (actual ha) b (predicted hb), congrArg f⟩)

variable {ys ps : List Nat}

theorem encoded_hits (ordered : keys.Pairwise (· < ·)) (actual : ys ⊆ keys) (predicted : ps ⊆ keys) :
    hits (ys.map (slot keys)) (ps.map (slot keys)) = hits ys ps :=
  (faithful_hits _ keys).mpr (fun _ ha _ hb => (slot_identity ordered ha hb).mp)
    ys ps actual predicted

def correct (ys ps : List Nat) (x : Nat) :=
  (ys.zip ps).countP fun r => r.1 == x && r.2 == x

theorem class_hits (ordered : keys.Pairwise (· < ·)) (actual : ys ⊆ keys) (predicted : ps ⊆ keys)
    {x : Nat} (hx : x ∈ keys) :
    correct (ys.map (slot keys)) (ps.map (slot keys)) (slot keys x) = correct ys ps x := by
  rw [correct, List.zip_map, List.countP_map, correct]
  apply List.countP_congr
  rintro ⟨a, b⟩ row
  obtain ⟨ha, hb⟩ := List.of_mem_zip row
  simp [slot_identity ordered (actual ha) hx, slot_identity ordered (predicted hb) hx]

-- Only labels with nonzero *actual* support contribute a recall. The
-- vocabulary can include additional labels found only in predictions.
def recalls (vocab ys ps : List Nat) :=
  (vocab.map fun x => (correct ys ps x, ys.count x)).filter fun pair => 0 < pair.2

theorem encoded_recalls (ordered : keys.Pairwise (· < ·))
    (actual : ys ⊆ keys) (predicted : ps ⊆ keys) :
    recalls (keys.map (slot keys)) (ys.map (slot keys)) (ps.map (slot keys)) = recalls keys ys ps := by
  rw [recalls, List.map_map, recalls]
  congr 1
  apply List.map_congr_left
  intro x hx
  exact Prod.ext (class_hits ordered actual predicted hx) (class_count ordered actual hx)

def f1Counts (ys ps : List Nat) (pos : Nat) :=
  (2 * correct ys ps pos, max 1 (ys.count pos + ps.count pos))

-- The binding first turns arbitrary labels into one-vs-rest indicators.
-- The requested positive key need not occur on either side.
def indicator (pos x : Nat) : Nat := if x = pos then 1 else 0

theorem f1_indicator (ys ps : List Nat) (pos : Nat) :
    f1Counts (ys.map (indicator pos)) (ps.map (indicator pos)) 1 = f1Counts ys ps pos := by
  have flag (x : Nat) : (indicator pos x == 1) = (x == pos) := by
    by_cases eq : x = pos <;> simp [indicator, eq]
  have count (xs : List Nat) : (xs.map (indicator pos)).count 1 = xs.count pos := by
    rw [List.count_eq_countP, List.countP_map, List.count_eq_countP]
    exact List.countP_congr (fun x _ => by simp [flag])
  rw [f1Counts, f1Counts, count, count]
  have tp : correct (ys.map (indicator pos)) (ps.map (indicator pos)) 1 = correct ys ps pos := by
    rw [correct, List.zip_map, List.countP_map, correct]
    exact List.countP_congr (fun x _ => by simp [flag])
  rw [tp]

theorem encoded_f1 (ordered : keys.Pairwise (· < ·)) (actual : ys ⊆ keys) (predicted : ps ⊆ keys)
    {pos : Nat} (positive : pos ∈ keys) :
    f1Counts (ys.map (slot keys)) (ps.map (slot keys)) (slot keys pos) = f1Counts ys ps pos := by
  rw [f1Counts, class_hits ordered actual predicted positive, class_count ordered actual positive,
    class_count ordered predicted positive, f1Counts]

-- Decision scores and thresholds are ranks in the supplied comparison
-- order. The positive label may be the smaller one, including on ties.
def classify (neg pos : Nat) (scores : List Int) (cut : Int) :=
  scores.map fun s => if cut ≤ s then pos else neg

theorem threshold_codes (f : Nat → Nat) (neg pos : Nat) (scores : List Int) (cut : Int) :
    classify (f neg) (f pos) scores cut = (classify neg pos scores cut).map f := by
  simp only [classify, List.map_map, List.map_inj_left, Function.comp_apply]
  intro s _
  split <;> rfl

abbrev Counts := (Nat × Nat) × List (Nat × Nat) × (Nat × Nat)

def counts (vocab ys ps : List Nat) (pos : Nat) : Counts :=
  ((hits ys ps, ys.length), recalls vocab ys ps, f1Counts ys ps pos)

theorem threshold_counts (ordered : keys.Pairwise (· < ·)) (actual : ys ⊆ keys)
    {neg pos : Nat} (hn : neg ∈ keys) (hp : pos ∈ keys) (scores : List Int) (cut : Int) :
    counts (keys.map (slot keys)) (ys.map (slot keys))
        (classify (slot keys neg) (slot keys pos) scores cut) (slot keys pos) =
      counts keys ys (classify neg pos scores cut) pos := by
  have predicted : classify neg pos scores cut ⊆ keys := by
    intro x h
    obtain ⟨s, _, rfl⟩ := List.mem_map.mp h
    split <;> assumption
  rw [threshold_codes, counts, counts, List.length_map, encoded_hits ordered actual predicted,
    encoded_recalls ordered actual predicted, encoded_f1 ordered actual predicted hp]

-- `rank` can aggregate any fixed list of fold statistics. With a common
-- grid, even the first winner of a tie is unchanged by exact coding.
theorem threshold_winner (ordered : keys.Pairwise (· < ·)) {neg pos : Nat}
    (hn : neg ∈ keys) (hp : pos ∈ keys) (folds : List (List Nat × List Int))
    (known : ∀ f ∈ folds, f.1 ⊆ keys) (rank : List Counts → Int)
    (grid : Nat → Int) (k : Nat) (nonempty : 0 < k) :
    let raw := fun i => rank (folds.map fun f => counts keys f.1 (classify neg pos f.2 (grid i)) pos)
    let coded := fun i => rank (folds.map fun f =>
      counts (keys.map (slot keys)) (f.1.map (slot keys))
        (classify (slot keys neg) (slot keys pos) f.2 (grid i)) (slot keys pos))
    let j := Selection.bestIndex coded k
    j < k ∧ ∀ i < k, raw i ≤ raw j ∧ (raw i = raw j → j ≤ i) := by
  intro raw coded j
  have same : coded = raw := by
    funext i
    apply congrArg rank
    apply List.map_congr_left
    intro f hf
    exact threshold_counts ordered (known f hf) hn hp _ _
  unfold j
  rw [same]
  exact Selection.best_index raw k nonempty

end LabelIdentity
