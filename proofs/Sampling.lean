import Stratified
import Streaming

namespace Sampling

-- The population consists of positions, not values. Two positions may
-- describe the same configuration or have identical training features.
def Positions (n k : Nat) (ids : List Nat) : Prop :=
  ids.length = k ∧ ids.Nodup ∧ ∀ i ∈ ids, i < n

-- A finite trace of interval returns. `none` means more draws would be
-- needed. The seen predicate models successful HashSet insertions.
def reject : Nat → (Nat → Bool) → List Nat → Option (List Nat)
  | 0, _, _ => some []
  | _+1, _, [] => none
  | k+1, seen, i :: rest =>
    if seen i then reject (k+1) seen rest else
      (reject k (fun j => seen j || j == i) rest).map (i :: ·)

private theorem unseen (trace : List Nat) (k : Nat) (seen : Nat → Bool) :
    let keys := (trace.filter fun j => !seen j).eraseDups
    reject k seen trace = if k ≤ keys.length then some (keys.take k) else none := by
  induction trace generalizing k seen with
  | nil => cases k <;> simp [reject]
  | cons i rest ih =>
    cases k with
    | zero => simp [reject]
    | succ k =>
      cases h : seen i with
      | true => simp [reject, h, ih]
      | false =>
        simp only [reject, h, Bool.false_eq_true, ↓reduceIte, ih]
        simp [List.eraseDups_cons, List.filter_filter, h, Bool.not_or, Bool.and_comm]

-- Rejection is complete exactly when enough distinct values have
-- appeared. Its order is first occurrence, regardless of collisions.
theorem rejection_order (trace : List Nat) (k : Nat) :
    reject k (fun _ => false) trace =
      if k ≤ trace.eraseDups.length then some (trace.eraseDups.take k) else none := by
  have all : trace.filter (fun _ => true) = trace := List.filter_eq_self.mpr (by simp)
  simpa [all] using unseen trace k (fun _ => false)

theorem rejection_positions (n k : Nat) (trace ids : List Nat)
    (bounds : ∀ i ∈ trace, i < n) (done : reject k (fun _ => false) trace = some ids) :
    Positions n k ids := by
  rw [rejection_order] at done
  split at done
  · next h =>
      cases Option.some.inj done
      exact ⟨by simp [Nat.min_eq_left h],
        (Stratified.distinct_keys trace).sublist (List.take_sublist _ _),
        fun i hi => bounds i (List.mem_eraseDups.mp (List.mem_of_mem_take hi))⟩
  · contradiction

-- One interval return for each visited upper bound, not a claim about
-- its distribution. Both the reservoir and descending swaps use this.
abbrev Draw := (i : Nat) → Fin (i+1)

-- A sweep can start in the order left over from the previous sweep.
-- Each step supplies the draws for one descending sequence of swaps.
def reshuffle (draw : Draw) (rows : List Nat) :=
  (Stratified.shufflePrefix draw rows.length rows.toArray (by simp)).toList

def sweeps (draws : List Draw) (rows : List Nat) :=
  (draws.map reshuffle).foldl (fun xs f => f xs) rows

-- Discharge the permutation assumption of the earlier restart result
-- for concrete interval draws, conditional on retaining order and draws.
theorem sweep_resume (rows : List Nat) (before after : List Draw) :
    sweeps after (sweeps before rows) = sweeps (before ++ after) rows ∧
      (sweeps (before ++ after) rows).Perm rows := by
  unfold sweeps
  rw [List.map_append]
  apply Streaming.mlp_shuffle_resume
  intro f hf xs
  rw [← List.map_append] at hf
  obtain ⟨draw, _, rfl⟩ := List.mem_map.mp hf
  simpa [reshuffle] using
    (Stratified.shuffle_perm draw xs.length xs.toArray (by simp)).toList

private theorem mapped_swap (a : Array Nat) (f : Nat → Nat) (i j : Nat)
    (hi : i < a.size) (hj : j < a.size) :
    (a.map f).swap i j (by simpa using hi) (by simpa using hj) = (a.swap i j hi hj).map f := by
  apply Array.ext (by simp)
  intro k _ _
  simp only [Array.getElem_map, Array.getElem_swap]
  split
  · rfl
  · split <;> rfl

private theorem mapped_shuffle (draw : Draw) (f : Nat → Nat) (n : Nat) (a : Array Nat)
    (bound : n ≤ a.size) :
    Stratified.shufflePrefix draw n (a.map f) (by simpa using bound) =
      (Stratified.shufflePrefix draw n a bound).map f := by
  induction n generalizing a with
  | zero => rfl
  | succ i ih =>
    cases i with
    | zero => rfl
    | succ i =>
      simp only [Stratified.shufflePrefix]
      simp only [mapped_swap a f (i+1) (draw (i+1)).val (by omega) (by omega)]
      exact ih _ _

private theorem mapped_sweeps (draws : List Draw) (f : Nat → Nat) (rows : List Nat) :
    sweeps draws (rows.map f) = (sweeps draws rows).map f := by
  induction draws generalizing rows with
  | nil => rfl
  | cons draw draws ih =>
    have step : reshuffle draw (rows.map f) = (reshuffle draw rows).map f := by
      simpa [reshuffle] using congrArg Array.toList
        (mapped_shuffle draw f rows.length rows.toArray (by simp))
    change sweeps draws (reshuffle draw (rows.map f)) = (sweeps draws (reshuffle draw rows)).map f
    rw [step, ih]

-- Linear SVMs form the order from positive costs. After *any* number
-- of sweeps, compacting away the inactive rows first gives exactly the
-- same coordinate order under the original row map. This assumes fixed
-- costs, labels and draws; removing rows can change class weighting.
theorem active_sweep (n : Nat) (active : Nat → Bool) (draws : List Draw) :
    let rows := (List.range n).filter active
    let packed := sweeps draws (List.range rows.length)
    (∀ i, (sweeps draws rows).count i = if i < n ∧ active i then 1 else 0) ∧
      packed.map (fun j => rows[j]?) = (sweeps draws rows).map some := by
  intro rows packed
  have order (ids : List Nat) : (sweeps draws ids).Perm ids := (sweep_resume ids [] draws).2
  constructor
  · intro i
    have unique : rows.Nodup := List.nodup_range.filter _
    rw [(order rows).count_eq, unique.count]
    simp [rows]
  · let get := fun (j : Nat) => rows[j]?.getD 0
    have read (j : Nat) (h : j < rows.length) : rows[j]? = some (get j) := by
      simp [get, List.getElem?_eq_getElem h]
    have table : (List.range rows.length).map get = rows := by
      apply List.ext_getElem (by simp)
      intro i _ hi
      simp [get, List.getElem?_eq_getElem hi]
    have same : packed.map get = sweeps draws rows := by
      unfold packed
      rw [← mapped_sweeps, table]
    rw [← same, List.map_map]
    exact List.map_congr_left fun j h =>
      read j (List.mem_range.mp ((order _).mem_iff.mp h))

def reservoir (k : Nat) (draw : Draw) : Nat → List Nat
  | 0 => List.range k
  | extra+1 =>
    let ids := reservoir k draw extra
    let i := k + extra
    let j := (draw i).val
    if j < k then ids.set j i else ids

-- Replace at most one slot by the newly visited population index.
-- That index was outside the old range, so cannot be in any other slot.
private theorem fresh_slot (n k j : Nat) (ids : List Nat) (old : Positions n k ids) :
    Positions (n+1) k (ids.set j n) := by
  obtain ⟨len, unique, bounds⟩ := old
  refine ⟨by simp [len], ?_, ?_⟩
  · apply List.pairwise_iff_getElem.mpr
    intro a b ha hb lt
    rw [List.getElem_set, List.getElem_set]
    rw [List.length_set] at ha hb
    have ne := List.pairwise_iff_getElem.mp unique a b ha hb lt
    have low := bounds _ (List.getElem_mem ha)
    have high := bounds _ (List.getElem_mem hb)
    split <;> split <;> omega
  · intro i mem
    obtain ⟨a, ha, rfl⟩ := List.mem_iff_getElem.mp mem
    rw [List.getElem_set]
    rw [List.length_set] at ha
    have := bounds _ (List.getElem_mem ha)
    split <;> omega

theorem reservoir_positions (k : Nat) (draw : Draw) (extra : Nat) :
    Positions (k+extra) k (reservoir k draw extra) := by
  induction extra with
  | zero => exact ⟨List.length_range, List.nodup_range, fun _ => List.mem_range.mp⟩
  | succ extra ih =>
    simp only [reservoir]
    split
    · exact fresh_slot _ _ _ _ ih
    · exact ⟨ih.1, ih.2.1, fun i hi => Nat.lt_succ_of_lt (ih.2.2 i hi)⟩

-- Backward reference for each slot: last replacement wins, otherwise
-- its initial value survives. Draws outside the reservoir are ignored.
theorem reservoir_slot (k : Nat) (draw : Draw) (extra j : Nat) (slot : j < k) :
    (reservoir k draw extra)[j]? =
      ((List.range' k extra).reverse.find? (fun i => (draw i).val == j)).or (some j) := by
  induction extra with
  | zero => simp [reservoir, List.getElem?_range slot]
  | succ extra ih =>
    rw [reservoir, List.range'_1_concat, List.reverse_append]
    have len := (reservoir_positions k draw extra).1
    by_cases hit : (draw (k+extra)).val = j
    · simp [hit, slot, len]
    · simp [hit]
      split <;> simp [hit, ih]

def permuted (n : Nat) (draw : Draw) := reshuffle draw (List.range n)

theorem permutation_order (n : Nat) (draw : Draw) :
    (permuted n draw).Perm (List.range n) := by
  simpa [permuted, reshuffle] using
    (Stratified.shuffle_perm draw n (List.range n).toArray (by simp)).toList

-- Truncation also handles more requested landmarks than observations.
theorem permutation_prefix (n k : Nat) (draw : Draw) :
    Positions n (min k n) ((permuted n draw).take k) := by
  have perm := permutation_order n draw
  exact ⟨by simp [perm.length_eq],
    (perm.nodup_iff.mpr List.nodup_range).sublist (List.take_sublist _ _),
    fun _ h => List.mem_range.mp (perm.mem_iff.mp (List.mem_of_mem_take h))⟩

-- Random imputation shuffles *positions in a filtered feature list*.
-- Looking up those positions yields exactly the original feature IDs,
-- each with its original multiplicity, with no failed reads.
theorem shuffled_ids (rows : List Nat) (draw : Draw) :
    ((permuted rows.length draw).map (fun j => rows[j]?)).Perm (rows.map some) := by
  have project : (List.range rows.length).map (fun j => rows[j]?) = rows.map some := by
    apply List.ext_getElem?
    intro j
    by_cases h : j < rows.length
    · simp [List.getElem?_range h, List.getElem?_eq_getElem h]
    · rw [List.getElem?_eq_none (by simp; omega), List.getElem?_eq_none (by simp; omega)]
  exact (permutation_order rows.length draw).map _ |>.trans (List.Perm.of_eq project)

-- The fraction comparison only selects a strategy. All three satisfy
-- the same contract, including the zero-size supports in a sparse axis.
inductive Plan (n : Nat) where
  | rejection (trace : List Nat) (bounds : ∀ i ∈ trace, i < n)
  | shuffle (draw : Draw)
  | replace (draw : Draw)

def subset (n k : Nat) : Plan n → Option (List Nat)
  | .rejection trace _ => reject k (fun _ => false) trace
  | .shuffle draw => some ((permuted n draw).take k)
  | .replace draw => some (reservoir k draw (n-k))

theorem subset_positions (n k : Nat) (plan : Plan n) (ids : List Nat)
    (ok : k ≤ n) (done : subset n k plan = some ids) : Positions n k ids := by
  cases plan with
  | rejection trace bounds => exact rejection_positions n k trace ids bounds done
  | shuffle draw =>
    rw [subset] at done
    rw [← Option.some.inj done]
    simpa [Nat.min_eq_left ok] using permutation_prefix n k draw
  | replace draw =>
    rw [subset] at done
    rw [← Option.some.inj done]
    simpa [Nat.add_sub_of_le ok] using reservoir_positions k draw (n-k)

-- At full coverage Rust uses the reservoir branch. No random word is
-- needed and exhaustive searches preserve the original grid order.
theorem full_grid (n budget : Nat) (draw : Draw) (all : n ≤ budget) :
    subset n (min budget n) (.replace draw) = some (List.range n) := by
  simp [subset, Nat.min_eq_right all, reservoir]

-- The Rust grid search compares *draw* indices and fits the selected
-- reference on all rows. Use a separate score per draw, so the argument
-- does not need deterministic fits or injective parameter values.
theorem sampled_refit {α : Type} (grid : List α) (budget : Nat) (plan : Plan grid.length)
    (ids : List Nat) (score : Nat → Int) (nonempty : 0 < grid.length) (positive : 0 < budget)
    (done : subset grid.length (min budget grid.length) plan = some ids) :
    let best := Selection.bestIndex score ids.length
    let sampled := ids.map (fun i => grid[i]?)
    ∃ origin value, ids[best]? = some origin ∧ grid[origin]? = some value ∧
      sampled[best]? = some (some value) ∧
      (∀ d, ids[d]? = some origin ↔ d = best) ∧
      (∀ d < ids.length, score d ≤ score best ∧ (score d = score best → best ≤ d)) := by
  intro best sampled
  obtain ⟨len, unique, bounds⟩ := subset_positions _ _ _ _ (Nat.min_le_right _ _) done
  obtain ⟨inside, optimum⟩ := Selection.best_index score ids.length (by omega)
  have valid := bounds _ (List.getElem_mem inside)
  have origin := List.getElem?_eq_getElem inside
  have value := List.getElem?_eq_getElem valid
  refine ⟨_, _, origin, value, ?_, ?_, optimum⟩
  · rw [List.getElem?_map, origin]; exact congrArg some value
  · intro d
    rw [← origin, eq_comm, List.Nodup.getElem?_inj inside unique, eq_comm]

-- FastMCD screens candidates on a shuffled submatrix. Mapping a local
-- support through its row table preserves both the size and original
-- row identities. The table itself can be a proper subset.
theorem local_positions (n m k : Nat) (rows slots : List Nat)
    (table : Positions n m rows) (valid : Positions m k slots) :
    ∃ ids, slots.map (fun j => rows[j]?) = ids.map some ∧ Positions n k ids := by
  let get := fun (j : Nat) => rows[j]?.getD 0
  have inside (j : Nat) (h : j ∈ slots) : j < rows.length := by
    rw [table.1]; exact valid.2.2 j h
  have read (j : Nat) (h : j ∈ slots) : rows[j]? = some (get j) := by
    simp [get, List.getElem?_eq_getElem (inside j h)]
  refine ⟨slots.map get, by rw [List.map_map]; exact List.map_congr_left read,
    by simp [valid.1], ?_, ?_⟩
  · apply List.pairwise_map.mpr
    apply List.Pairwise.imp_of_mem _ valid.2.1
    intro a b ha hb ne eq
    apply ne
    apply (List.Nodup.getElem?_inj (inside a ha) table.2.1).mp
    rw [read _ ha, read _ hb, show get a = get b from eq]
  · intro i hi
    obtain ⟨a, ha, rfl⟩ := List.mem_map.mp hi
    exact table.2.2 _ (List.mem_of_getElem? (read a ha))

-- Bagging without replacement writes 1 to the drawn rows, then builds
-- the active list by increasing original index. No weight is lost to
-- repeated writes, and no unselected ID becomes active.
def mark (seen : Nat → Bool) (i j : Nat) := j == i || seen j

theorem sample_mask (n k : Nat) (ids : List Nat) (valid : Positions n k ids) :
    let mask := ids.foldl mark (fun _ => false)
    ((List.range n).filter mask).Perm ids := by
  intro mask
  have flagged (xs : List Nat) (seen : Nat → Bool) (j : Nat) :
      xs.foldl mark seen j = true ↔ j ∈ xs ∨ seen j = true := by
    induction xs generalizing seen with
    | nil => simp
    | cons i xs ih => simp [mark, ih]; grind
  have distinct : ((List.range n).filter mask).Nodup := List.nodup_range.filter _
  apply List.perm_iff_count.mpr
  intro i
  rw [distinct.count, valid.2.1.count]
  by_cases hi : i ∈ ids
  · simp [mask, flagged, hi, valid.2.2 i hi]
  · simp [mask, flagged, hi]

-- A sparse projection attaches signs in draw order, then sorts pairs.
-- Assume just a sorted permutation, not stability of the unstable sort.
theorem signed_support {α : Type} (n k : Nat) (ids : List Nat) (values : List α)
    (pairs : List (Nat × α)) (valid : Positions n k ids) (size : values.length = k)
    (order : pairs.Perm (ids.zip values)) (sorted : pairs.Pairwise (fun a b => a.1 ≤ b.1)) :
    Positions n k (pairs.map Prod.fst) ∧ (pairs.map Prod.fst).Pairwise (· < ·) ∧
      ∀ j, (hi : j < ids.length) → (hv : j < values.length) → (ids[j], values[j]) ∈ pairs := by
  have keys := order.map Prod.fst
  rw [List.map_fst_zip (by simp [size, valid.1])] at keys
  have distinct := keys.nodup_iff.mpr valid.2.1
  have weak : (pairs.map Prod.fst).Pairwise (· ≤ ·) := List.pairwise_map.mpr sorted
  refine ⟨⟨keys.length_eq.trans valid.1, distinct, fun i h => valid.2.2 i (keys.mem_iff.mp h)⟩,
    (weak.and distinct).imp (fun h => Nat.lt_of_le_of_ne h.1 h.2), ?_⟩
  intro j hi hv
  have h : j < (ids.zip values).length := by rw [List.length_zip]; omega
  have present := List.getElem_mem h
  rw [List.getElem_zip] at present
  exact order.mem_iff.mpr present

-- The Python finite-grid wrapper concatenates Cartesian blocks. It
-- processes keys in reverse sorted order, taking the fastest digit
-- first. Widths denote positions, not the number of unique values.
def decode (index : Nat) : List Nat → List Nat
  | [] => []
  | w :: ws => index % w :: decode (index / w) ws

def encode : List Nat → List Nat → Nat
  | w :: ws, d :: ds => d + w * encode ws ds
  | _, _ => 0

def Fits : List Nat → List Nat → Prop
  | [], [] => True
  | w :: ws, d :: ds => d < w ∧ Fits ws ds
  | _, _ => False

-- An empty dictionary contributes one position with no digits.
theorem grid_digits (ws : List Nat) (index : Nat) (inside : index < ws.prod) :
    Fits ws (decode index ws) ∧ encode ws (decode index ws) = index := by
  induction ws generalizing index with
  | nil =>
    simp only [List.prod_nil] at inside
    simp [decode, Fits, encode, show index = 0 by omega]
  | cons w ws ih =>
    rw [List.prod_cons] at inside
    have positive : 0 < w := by
      cases w with
      | zero => simp at inside
      | succ => omega
    obtain ⟨fits, back⟩ := ih (index / w) (Nat.div_lt_of_lt_mul inside)
    rw [decode, Fits, encode, back]
    exact ⟨⟨Nat.mod_lt _ positive, fits⟩, Nat.mod_add_div _ _⟩

def offsets (start : Nat) (widths : List Nat) := widths.scanl (· + ·) start

-- bisect_right is specified by the size of the initial segment ≤ i.
-- Start at any offset to cover a suffix of the concatenated grid.
def block (start i : Nat) (widths : List Nat) :=
  ((offsets start widths).takeWhile fun x => decide (x ≤ i)).length - 1

theorem grid_block (start i : Nat) (widths : List Nat)
    (lo : start ≤ i) (hi : i < start + widths.sum) :
    let b := block start i widths
    ∃ base width, (offsets start widths)[b]? = some base ∧ widths[b]? = some width ∧
      (offsets start widths)[b+1]? = some (base+width) ∧ base ≤ i ∧ i < base + width := by
  induction widths generalizing start with
  | nil => simp at hi; omega
  | cons w ws ih =>
    rw [List.sum_cons, ← Nat.add_assoc] at hi
    by_cases stop : i < start + w
    · have atFirst : block start i (w :: ws) = 0 := by
        cases ws <;> simp [block, offsets, lo, Nat.not_le.mpr stop]
      rw [atFirst]
      refine ⟨start, w, by simp [offsets], rfl, ?_, lo, stop⟩
      cases ws <;> simp [offsets]
    · have next : start + w ≤ i := by omega
      have later : block start i (w :: ws) = block (start+w) i ws + 1 := by
        cases ws <;> simp [block, offsets, lo, next]
      rw [later]
      obtain ⟨base, width, first, here, last, lower, upper⟩ := ih (start+w) next hi
      refine ⟨base, width, ?_, here, ?_, lower, upper⟩
      · simpa [offsets] using first
      · simpa [offsets] using last

theorem grid_position (blocks : List (List Nat)) (i : Nat)
    (inside : i < (blocks.map List.prod).sum) :
    let widths := blocks.map List.prod
    let b := block 0 i widths
    ∃ base ws, blocks[b]? = some ws ∧ (offsets 0 widths)[b]? = some base ∧
      Fits ws (decode (i-base) ws) ∧ base + encode ws (decode (i-base) ws) = i := by
  intro widths b
  obtain ⟨base, width, atBase, atWidth, _, lo, hi⟩ :=
    grid_block 0 i widths (by omega) (by simpa [widths] using inside)
  change (blocks.map List.prod)[b]? = some width at atWidth
  rw [List.getElem?_map] at atWidth
  cases slot : blocks[b]? with
  | none => simp [slot] at atWidth
  | some ws =>
    simp [slot] at atWidth
    obtain ⟨fits, eq⟩ := grid_digits ws (i-base) (by omega)
    exact ⟨base, ws, rfl, atBase, fits, by rw [eq]; omega⟩

end Sampling
