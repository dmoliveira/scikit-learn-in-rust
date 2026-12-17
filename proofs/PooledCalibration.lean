import LabelIdentity
import Stratified

namespace PooledCalibration

open CrossFit ClassColumns

variable {keys : List Nat} {plan : Nat → Fold} {k n i f r j key : Nat}

-- The native class set can stop as soon as it reaches the global width.
-- No label outside the global vocabulary can occur in a training slice.
theorem training_prefix (ordered : keys.Pairwise (· < ·)) (train : List Nat)
    (known : train ⊆ keys) :
    (∃ xs, xs <+: train ∧ xs.eraseDups.length = keys.length) ↔ keys ⊆ train := by
  constructor
  · rintro ⟨xs, initial, size⟩
    have subset : xs.eraseDups ⊆ keys :=
      fun _ h => known (initial.subset (List.mem_eraseDups.mp h))
    have valid := (subset_columns ordered).mpr ⟨subset, Stratified.distinct_keys xs⟩
    have perm := (complete_columns ordered).mp ⟨valid, size⟩
    exact fun _ h => initial.subset (List.mem_eraseDups.mp (perm.symm.subset h))
  · intro all
    have perm : train.eraseDups.Perm keys := by
      rw [List.perm_ext_iff_of_nodup (Stratified.distinct_keys _) (ordered.imp Nat.ne_of_lt)]
      exact fun _ => List.mem_eraseDups.trans ⟨fun h => known h, fun h => all h⟩
    exact ⟨train, ⟨[], by simp⟩, perm.length_eq⟩

-- A failed mark rejects immediately. A successful scan with a single
-- untouched position is still a failure, even for an all-zero response.
def Filled (n : Nat) (ids : List Nat) :=
  ∃ seen, Selection.markRows n ids (fun _ => false) = some seen ∧ ∀ i < n, seen i = true

theorem complete_scan (n : Nat) (ids : List Nat) :
    Filled n ids ↔ ids.Perm (List.range n) := by
  unfold Filled
  rw [Selection.mark_exact]
  simp only [and_true]
  split
  · rename_i valid
    rw [List.perm_ext_iff_of_nodup valid.1 List.nodup_range]
    constructor
    · rintro ⟨seen, hit, covered⟩ i
      cases Option.some.inj hit
      rw [List.mem_range]
      exact ⟨valid.2 i, fun hi => by simpa using covered i hi⟩
    · exact fun same => ⟨_, rfl, fun i hi => by simp [(same i).mpr (List.mem_range.mpr hi)]⟩
  · rename_i invalid
    refine ⟨by simp, fun perm => False.elim (invalid ⟨perm.symm.nodup List.nodup_range, ?_⟩)⟩
    exact fun _ h => List.mem_range.mp (perm.subset h)

-- The bitmap plus within-fold separation and the stacking owner check
-- have the same acceptance criterion. Neither requires a complement.
theorem pooled_partition (plan : Nat → Fold) (k n : Nat) :
    (Filled n (tests plan k) ∧ ∀ f < k, ∀ i ∈ (plan f).train, i ∉ (plan f).test) ↔
      Accepted plan k n := by
  rw [complete_scan, stack_partition]

variable {A B X : Type} {block : Nat → List A}

def Shaped (plan : Nat → Fold) (k : Nat) (block : Nat → List A) :=
  ∀ f < k, (block f).length = (plan f).test.length

def entries (plan : Nat → Fold) (k : Nat) (block : Nat → List A) :=
  (List.range k).flatMap fun f => (plan f).test.zip (block f)

def write (table : Nat → A) (entry : Nat × A) (i : Nat) :=
  if i = entry.1 then entry.2 else table i

def scatter (plan : Nat → Fold) (k : Nat) (block : Nat → List A) (init : Nat → A) :=
  (entries plan k block).foldl write init

-- Count the actual writes after zipping each returned batch with its IDs.
theorem destinations (ok : Accepted plan k n) (shape : Shaped plan k block) :
    ((entries plan k block).map Prod.fst).Perm (List.range n) := by
  have ids : (entries plan k block).map Prod.fst = tests plan k := by
    rw [entries, List.map_flatMap, tests, List.flatMap_def, List.flatMap_def]
    exact congrArg List.flatten (List.map_congr_left fun f hf =>
      List.map_fst_zip (Nat.le_of_eq (shape f (List.mem_range.mp hf)).symm))
  rw [ids]
  exact ((stack_partition _ _ _).mp ok).1

private theorem saved {xs : List (Nat × A)} {v : A}
    (unique : (xs.map Prod.fst).Nodup) (hit : (i, v) ∈ xs) (init : Nat → A) :
    xs.foldl write init i = v := by
  have skip (ys : List (Nat × A)) (miss : i ∉ ys.map Prod.fst) (acc : Nat → A) :
      ys.foldl write acc i = acc i := by
    induction ys generalizing acc with
    | nil => rfl
    | cons p ys ih =>
      simp only [List.map_cons, List.mem_cons, not_or] at miss
      rw [List.foldl_cons, ih miss.2, write, ite_eq_right miss.1]
  obtain ⟨before, after, rfl⟩ := List.mem_iff_append.mp hit
  rw [List.map_append, List.map_cons] at unique
  have fresh := (List.nodup_cons.mp (List.nodup_append.mp unique).2.1).1
  rw [List.foldl_append, List.foldl_cons, skip _ fresh]
  simp [write]

theorem held_out_write (ok : Accepted plan k n) (shape : Shaped plan k block)
    (bound : f < k) (row : (plan f).test[r]? = some i) {v : A} (value : (block f)[r]? = some v)
    (init : Nat → A) : scatter plan k block init i = v := by
  apply saved ((destinations ok shape).symm.nodup List.nodup_range)
  refine List.mem_flatMap.mpr ⟨f, List.mem_range.mpr bound, ?_⟩
  obtain ⟨hr, eq⟩ := List.getElem?_eq_some_iff.mp row
  obtain ⟨hv, read⟩ := List.getElem?_eq_some_iff.mp value
  exact List.mem_iff_getElem.mpr ⟨r, by rw [List.length_zip]; omega,
    by rw [List.getElem_zip, eq, read]⟩

-- One local row supplies *all* columns, regardless of the initial table.
theorem pooled_row (ok : Accepted plan k n) (shape : Shaped plan k block) (inside : i < n) :
    ∃ (f r : Nat) (v : A), HeldOut plan k i f ∧ (plan f).test[r]? = some i ∧ (block f)[r]? = some v ∧
      ∀ init, scatter plan k block init i = v := by
  obtain ⟨f, owned⟩ := stack_holdout ok inside
  obtain ⟨r, row⟩ := List.mem_iff_getElem?.mp ((owned.test f owned.bound).mpr rfl)
  have fits : r < (block f).length := by
    rw [shape f owned.bound]
    exact (List.getElem?_eq_some_iff.mp row).choose
  exact ⟨f, r, _, owned, row, List.getElem?_eq_getElem fits,
    held_out_write ok shape owned.bound row (List.getElem?_eq_getElem fits)⟩

-- Rust prepares each batch before placement. Python places aligned raw
-- rows first. A deterministic per-row conversion (including clipping and
-- a logit) is applied exactly once in either schedule on valid inputs.
theorem prepare_once (ok : Accepted plan k n) (shape : Shaped plan k block)
    (prepare : A → B) (raw : Nat → A) (ready : Nat → B) (inside : i < n) :
    scatter plan k (fun f => (block f).map prepare) ready i =
      prepare (scatter plan k block raw i) := by
  obtain ⟨f, r, v, held, row, value, read⟩ := pooled_row ok shape inside
  rw [read]
  apply held_out_write ok _ held.bound row
  · simp [value]
  · exact fun f hf => by simp [shape f hf]

def batches (plan : Nat → Fold) (x : Nat → X) (y : Nat → Nat)
    (respond : List (X × Nat) → List X → List A) (f : Nat) :=
  respond ((plan f).train.map fun i => (x i, y i)) ((plan f).test.map x)

-- Only the response is independent of its held-out target. The curve
-- deliberately consumes that target; even the refit may depend on it.
theorem excluded_target (ok : Accepted plan k n) (inside : i < n) (x : Nat → X)
    (y z : Nat → Nat) (respond : List (X × Nat) → List X → List A)
    (same : ∀ t, t ≠ i → y t = z t)
    (before : Shaped plan k (batches plan x y respond))
    (after : Shaped plan k (batches plan x z respond)) (a b : Nat → A) :
    scatter plan k (batches plan x y respond) a i =
      scatter plan k (batches plan x z respond) b i := by
  obtain ⟨f, r, v, held, row, value, read⟩ := pooled_row ok before inside
  have train : (plan f).train.map (fun t => (x t, y t)) =
      (plan f).train.map (fun t => (x t, z t)) := by
    apply List.map_congr_left
    intro t ht
    rw [same t (fun eq => held.excluded (eq ▸ ht))]
  rw [read]
  symm
  exact held_out_write ok after held.bound row (by simpa only [batches, train] using value) b

-- A frozen, batch-independent base gives the same curve inputs as a
-- single prediction on the calibration set, even with gapped training.
theorem frozen_rows (ok : Accepted plan k n) (predict init : Nat → A) :
    (List.range n).map (scatter plan k (fun f => (plan f).test.map predict) init) =
      (List.range n).map predict := by
  apply List.map_congr_left
  intro i hi
  obtain ⟨f, held⟩ := stack_holdout ok (List.mem_range.mp hi)
  obtain ⟨r, row⟩ := List.mem_iff_getElem?.mp ((held.test f held.bound).mpr rfl)
  have shape : Shaped plan k (fun f => (plan f).test.map predict) := fun _ _ => List.length_map _
  exact held_out_write ok shape held.bound row (by simp [row]) _

-- The binary full-row representation drops only the lower key. All
-- multiclass curves consume their own column, including class zero.
def offset (keys : List Nat) := if keys.length = 2 then 1 else 0
def curveKeys (keys : List Nat) := keys.drop (offset keys)

theorem curve_layout (keys : List Nat) (width : 2 ≤ keys.length) :
    (curveKeys keys).length = (if keys.length = 2 then 1 else keys.length) ∧
      ∀ j, (curveKeys keys)[j]? = keys[offset keys + j]? := by
  refine ⟨?_, fun _ => List.getElem?_drop⟩
  rw [curveKeys, List.length_drop, offset]
  split <;> omega

-- Orient a single binary response before filling a two-column pool.
-- The synthesized first column is never read by the curve. In exact
-- units total is one for probabilities, zero for opposite margins.
theorem binary_projection (lo hi : Nat) (lt : lo < hi) (total positive : Int)
    (names : List Nat) (perm : names.Perm [lo, hi]) (prepare : Int → B) :
    let reported := if names[1]? = some hi then positive else total - positive
    let score := if names = [lo, hi] then reported else total - reported
    curveKeys [lo, hi] = [hi] ∧
      [total - score, score][offset [lo, hi]]?.map prepare = some (prepare positive) := by
  have eq := binary_response lo hi lt total positive perm
  dsimp only at eq ⊢
  rw [eq]
  exact ⟨rfl, rfl⟩

-- Check the *source* of a requested global column, not just that the
-- scatter preserves members of the local label list.
theorem source_column (ordered : keys.Pairwise (· < ·))
    (atKey : (curveKeys keys)[j]? = some key)
    {names : List Nat} (complete : names.Perm keys)
    (values : List A) (width : names.length = values.length) (initial : A) :
    ∃ (c : Nat) (v : A), names[c]? = some key ∧ values[c]? = some v ∧
      aligned keys names values initial (offset keys + j) = v := by
  rw [curveKeys, List.getElem?_drop] at atKey
  obtain ⟨c, hc, label⟩ := List.mem_iff_getElem.mp (complete.symm.subset (List.mem_of_getElem? atKey))
  have valid := ((complete_columns ordered).mpr complete).1
  have read := (reported_column ordered valid values width (fun _ => initial) c hc).2
  rw [label, ordered_slot ordered atKey] at read
  exact ⟨c, _, List.getElem?_eq_some_iff.mpr ⟨hc, label⟩, List.getElem?_eq_getElem (by omega), read⟩

-- Encoded Python target IDs are paired with scores in original row
-- order. A Rust direct comparison to the original class key is equivalent.
def curveData (keys : List Nat) (n : Nat) (y : Nat → Nat) (table : Nat → Nat → A)
    (prepare : A → B) :=
  (List.range (curveKeys keys).length).map fun j =>
    (List.range n).map fun i =>
      (prepare (table i (offset keys + j)), decide (slot keys (y i) = offset keys + j))

theorem curve_target (ordered : keys.Pairwise (· < ·)) (atKey : (curveKeys keys)[j]? = some key)
    (inside : i < n) (y : Nat → Nat) (known : y i ∈ keys) (table : Nat → Nat → A)
    (prepare : A → B) :
    ((curveData keys n y table prepare)[j]?.bind fun points => points[i]?) =
      some (prepare (table i (offset keys + j)), decide (y i = key)) := by
  have bound := (List.getElem?_eq_some_iff.mp atKey).choose
  rw [curveKeys, List.getElem?_drop] at atKey
  have eq := LabelIdentity.slot_identity ordered known (List.mem_of_getElem? atKey)
  rw [ordered_slot ordered atKey] at eq
  simp [curveData, List.getElem?_range bound, List.getElem?_range inside, eq]

def fullRows (keys : List Nat) (names : Nat → List Nat) (values : Nat → List (List A))
    (initial : A) (f : Nat) :=
  (values f).map fun row => aligned keys (names f) row initial

-- The requested point of an actual curve can be traced all the way
-- back to a local row and column of a model trained without that row.
-- Fold and refit permutations may differ. No padding values are used.
theorem pooled_curve (ok : Accepted plan k n) (inside : i < n)
    (ordered : keys.Pairwise (· < ·)) (atKey : (curveKeys keys)[j]? = some key)
    (y : Nat → Nat) (known : y i ∈ keys)
    (names : Nat → List Nat) (values : Nat → List (List A))
    (complete : ∀ f < k, (names f).Perm keys) (rows : Shaped plan k values)
    (width : ∀ f < k, ∀ row ∈ values f, (names f).length = row.length)
    (initial : A) (init : Nat → Nat → A) (prepare : A → B) :
    let table := scatter plan k (fullRows keys names values initial) init
    ∃ (f r c : Nat) (row : List A) (v : A),
      HeldOut plan k i f ∧ (plan f).test[r]? = some i ∧ (values f)[r]? = some row ∧
      (names f)[c]? = some key ∧ row[c]? = some v ∧
      ((curveData keys n y table prepare)[j]?.bind fun points => points[i]?) =
        some (prepare v, decide (y i = key)) := by
  have shape : Shaped plan k (fullRows keys names values initial) :=
    fun f hf => by simp [fullRows, rows f hf]
  obtain ⟨f, r, result, held, index, returned, read⟩ := pooled_row ok shape inside
  rw [fullRows, List.getElem?_map] at returned
  obtain ⟨row, hv, rfl⟩ := Option.map_eq_some_iff.mp returned
  obtain ⟨c, v, label, source, value⟩ := source_column ordered atKey (complete f held.bound)
    row (width f held.bound row (List.mem_of_getElem? hv)) initial
  refine ⟨f, r, c, row, v, held, index, hv, label, source, ?_⟩
  rw [curve_target ordered atKey inside y known, read, value]

variable {M C : Type}

-- The successful pooled schedule logs the training rows for each fit,
-- storing only the response rows until the curve fit has completed.
def collect (plan : Nat → Fold) (fit : List Nat → M) (respond : M → List Nat → List A)
    (state : List (List Nat) × (Nat → A)) (f : Nat) :=
  let split := plan f
  let scores := respond (fit split.train) split.test
  (state.1 ++ [split.train], (split.test.zip scores).foldl write state.2)

def run (plan : Nat → Fold) (k n : Nat) (fit : List Nat → M) (respond : M → List Nat → List A)
    (init : Nat → A) (calibrate : (Nat → A) → C) :=
  let result := (List.range k).foldl (collect plan fit respond) ([], init)
  let curves := calibrate result.2
  (result.1 ++ [List.range n], [(fit (List.range n), curves)])

-- Compare the interleaved fitting loop with independent fold predictions,
-- a single ordered scatter, and one all-row classifier paired with its map.
theorem refit_result (plan : Nat → Fold) (k n : Nat) (fit : List Nat → M)
    (respond : M → List Nat → List A) (init : Nat → A) (calibrate : (Nat → A) → C) :
    let predicted := fun f => respond (fit (plan f).train) (plan f).test
    run plan k n fit respond init calibrate =
      ((List.range k).map (fun f => (plan f).train) ++ [List.range n],
        [(fit (List.range n), calibrate (scatter plan k predicted init))]) := by
  intro predicted
  have loop (fs : List Nat) (log : List (List Nat)) (table : Nat → A) :
      fs.foldl (collect plan fit respond) (log, table) =
        (log ++ fs.map (fun f => (plan f).train),
          (fs.flatMap fun f => (plan f).test.zip (predicted f)).foldl write table) := by
    induction fs generalizing log table with
    | nil => simp
    | cons f fs ih =>
      rw [List.foldl_cons, collect, ih]
      simp [List.foldl_append, predicted]
  simp only [run, loop, List.nil_append, scatter, entries]

theorem single_refit (ok : Accepted plan k n) (nonempty : ∀ f < k, (plan f).test ≠ [])
    (fit : List Nat → M) (respond : M → List Nat → List A)
    (init : Nat → A) (calibrate : (Nat → A) → C) :
    let log := (run plan k n fit respond init calibrate).1
    log.length = k + 1 ∧ log.count (List.range n) = 1 := by
  obtain ⟨perm, split⟩ := (stack_partition _ _ _).mp ok
  have missing : List.range n ∉ (List.range k).map (fun f => (plan f).train) := by
    intro full
    obtain ⟨f, hf, eq⟩ := List.mem_map.mp full
    obtain ⟨i, test⟩ := List.exists_mem_of_ne_nil _ (nonempty f (List.mem_range.mp hf))
    apply split f (List.mem_range.mp hf) i _ test
    rw [eq]
    exact perm.subset (List.mem_flatMap.mpr ⟨f, hf, test⟩)
  rw [refit_result]
  simp [List.count_append, List.count_eq_zero_of_not_mem missing]

end PooledCalibration
