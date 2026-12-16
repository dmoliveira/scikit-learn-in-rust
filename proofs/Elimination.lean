import Selection

namespace Elimination

-- Natural keys encode the order of the finite magnitudes returned by
-- one fit. Ties remove the lower original column first. The keys can
-- change completely on the next fit, even for columns which survive.
abbrev precedes (key : Nat → Nat) (a b : Nat) : Prop :=
  key a < key b ∨ (key a = key b ∧ a < b)

def less (key : Nat → Nat) (a b : Nat) := decide (precedes key a b)

def order (key : Nat → Nat) (ids : List Nat) :=
  ids.mergeSort fun a b => decide (key a < key b ∨ (key a = key b ∧ a ≤ b))

private theorem sorted (key : Nat → Nat) (ids : List Nat) (unique : ids.Nodup) :
    (order key ids).Perm ids ∧ (order key ids).Pairwise (precedes key) := by
  have perm : (order key ids).Perm ids := List.mergeSort_perm _ _
  have weak := List.pairwise_mergeSort
    (le := fun a b => decide (key a < key b ∨ (key a = key b ∧ a ≤ b)))
    (by simp; omega) (by simp; omega) ids
  refine ⟨perm, (weak.and (perm.nodup_iff.mpr unique)).imp ?_⟩
  intro a b h
  simp only [decide_eq_true_eq] at h
  unfold precedes
  omega

-- Rust sorts local positions and writes discarded[indices[i]]. Equivalently
-- we can sort the original IDs directly. A stable tie on a compact position
-- is a tie by original ID because indices are strictly increasing.
def column (ids : List Nat) (i : Nat) := ids[i]?.getD 0

theorem original_order (ids : List Nat) (weight : Nat → Nat)
    (increasing : ids.Pairwise (· < ·)) :
    let positions := order weight (List.range ids.length)
    (∀ i ∈ positions, ids[i]? = some (column ids i)) ∧
      positions.map (column ids) = order (fun j => weight (ids.idxOf j)) ids := by
  intro positions
  have unique : ids.Nodup := increasing.imp Nat.ne_of_lt
  obtain ⟨perm, ordered⟩ := sorted weight (List.range ids.length) List.nodup_range
  have inside (i : Nat) (hi : i ∈ positions) := List.mem_range.mp (perm.mem_iff.mp hi)
  have read (i : Nat) (h : i < ids.length) : column ids i = ids[i] := by
    simp [column, List.getElem?_eq_getElem h]
  have table : (List.range ids.length).map (column ids) = ids := by
    apply List.ext_getElem (by simp)
    intro i _ hi
    simp [read i hi]
  obtain ⟨perm', ordered'⟩ := sorted (fun j => weight (ids.idxOf j)) ids unique
  refine ⟨fun i hi => by rw [read _ (inside i hi), List.getElem?_eq_getElem (inside i hi)], ?_⟩
  have same := perm.map (column ids)
  rw [table] at same
  apply (same.trans perm'.symm).eq_of_pairwise _ _ ordered'
  · intro a b _ _ ab ba
    unfold precedes at ab ba
    omega
  · apply List.pairwise_map.mpr
    apply ordered.imp_of_mem
    intro a b ha hb h
    have ia := inside a ha
    have ib := inside b hb
    simp only [precedes, read a ia, read b ib, unique.idxOf_getElem] at h ⊢
    exact h.imp_right fun tie => ⟨tie.1, increasing.rel_getElem_of_lt ia ib tie.2⟩

private theorem prefix_count (key : Nat → Nat) (ids : List Nat) (j k : Nat)
    (inOrder : ids.Pairwise (precedes key)) (present : j ∈ ids) :
    j ∈ ids.take k ↔ ids.countP (fun i => less key i j) < k := by
  induction ids generalizing k with
  | nil => simp at present
  | cons a rest ih =>
    obtain ⟨first, tail⟩ := List.pairwise_cons.mp inOrder
    cases k with
    | zero => simp
    | succ k =>
      by_cases eq : j = a
      · subst j
        have zero : (a :: rest).countP (fun i => less key i a) = 0 := by
          apply List.countP_eq_zero.mpr
          intro i hi
          simp only [less, decide_eq_true_eq, precedes]
          rcases List.mem_cons.mp hi with rfl | later
          · omega
          · have h := first i later
            unfold precedes at h
            omega
        simp [zero]
      · have later := (List.mem_cons.mp present).resolve_left eq
        have hit : less key a j = true := decide_eq_true (first j later : precedes key a j)
        simp [hit, eq, ih k tail later]

def removed (key : Nat → Nat) (ids : List Nat) (k : Nat) := (order key ids).take k

-- Independent specification by pairwise comparisons, without sorting.
theorem removal_rule (key : Nat → Nat) (ids : List Nat) (k j : Nat) (unique : ids.Nodup) :
    j ∈ removed key ids k ↔
      j ∈ ids ∧ ids.countP (fun i => less key i j) < k := by
  obtain ⟨perm, ordered⟩ := sorted key ids unique
  rw [removed, ← perm.mem_iff, ← perm.countP_eq]
  exact ⟨fun h => ⟨List.mem_of_mem_take h,
    (prefix_count _ _ _ _ ordered (List.mem_of_mem_take h)).mp h⟩,
    fun h => (prefix_count _ _ _ _ ordered h.1).mpr h.2⟩

structure State where
  ids : List Nat
  rank : Nat → Nat

def initial (p : Nat) : State := ⟨List.range p, fun _ => 1⟩

-- Only rank entries at original positions j < p are observable.
structure Valid (p : Nat) (s : State) : Prop where
  increasing : s.ids.Pairwise (· < ·)
  bounds : ∀ j ∈ s.ids, j < p
  selected : ∀ j < p, j ∈ s.ids ↔ s.rank j = 1
  ranks : ∀ j < p, 1 ≤ s.rank j ∧ s.rank j + s.ids.length ≤ p + 1

def prune (s : State) (key : Nat → Nat) (k : Nat) : State :=
  let gone := removed key s.ids k
  ⟨s.ids.filter (fun j => !gone.contains j),
   fun j => if 1 < s.rank j ∨ j ∈ gone then s.rank j + 1 else s.rank j⟩

theorem prune_width (s : State) (key : Nat → Nat) (k : Nat) (unique : s.ids.Nodup)
    (fits : k ≤ s.ids.length) :
    (prune s key k).ids.length + k = s.ids.length := by
  let gone := removed key s.ids k
  have perm := (sorted key s.ids unique).1
  have size : gone.length = k := by
    simp [gone, removed, perm.length_eq, Nat.min_eq_left fits]
  have once : gone.Nodup := (perm.nodup_iff.mpr unique).sublist (List.take_sublist _ _)
  have marked : (s.ids.filter gone.contains).Perm gone := by
    apply (List.perm_ext_iff_of_nodup (unique.filter _) once).mpr
    intro j
    simp only [List.mem_filter, List.contains_iff_mem]
    exact ⟨And.right, fun hj => ⟨perm.mem_iff.mp (List.mem_of_mem_take hj), hj⟩⟩
  have partition := (List.filter_append_perm gone.contains s.ids).length_eq
  rw [List.length_append, marked.length_eq, size, Nat.add_comm] at partition
  exact partition

-- Newly removed columns start at two. Previous removals also age by
-- one; surviving IDs retain original order. At positive widths even the
-- oldest rank is at most the initial width.
theorem prune_valid (p : Nat) (s : State) (key : Nat → Nat) (k : Nat)
    (valid : Valid p s) (positive : 0 < k) (fits : k ≤ s.ids.length) :
    Valid p (prune s key k) := by
  have size := prune_width s key k (valid.increasing.imp Nat.ne_of_lt) fits
  refine ⟨valid.increasing.filter _, fun j h => valid.bounds j (List.mem_filter.mp h).1, ?_, ?_⟩
  · intro j hj
    have := valid.ranks j hj
    simp [prune, valid.selected j hj]
    split <;> grind
  · intro j hj
    have := valid.ranks j hj
    simp only [prune] at size ⊢
    split <;> omega

-- Rust's direct loop caps the removal; the CV path caps the next width.
-- Both subtractions are natural (saturating), even if step exceeds p.
theorem capped_step (width target step : Nat) (fits : target ≤ width) :
    width - max target (width - step) = min step (width - target) ∧
    width - min step (width - target) = max target (width - step) := by omega

-- All widths *after* the initial fit, in elimination order. Invalid
-- zero steps are rejected by the caller before constructing a path.
def reductions (target step width : Nat) : List Nat :=
  if target < width ∧ 0 < step then
    let next := max target (width - step)
    next :: reductions target step next
  else []
termination_by width
decreasing_by omega

theorem width_path (target step width : Nat) (positive : 0 < step) (fits : target ≤ width) :
    let path := width :: reductions target step width
    path.Pairwise (· > ·) ∧ path.getLast? = some target ∧
      ∀ w ∈ path, target ≤ w ∧ w ≤ width := by
  induction width using Nat.strongRecOn with
  | ind width ih =>
    rw [reductions]
    split
    · let next := max target (width - step)
      have smaller : next < width := by unfold next; omega
      obtain ⟨sortedTail, last, bounds⟩ := ih next smaller (Nat.le_max_left _ _)
      refine ⟨List.pairwise_cons.mpr ⟨fun w h => Nat.lt_of_le_of_lt (bounds w h).2 smaller,
        sortedTail⟩, ?_, ?_⟩
      · rw [List.getLast?_cons_of_ne_nil (by simp)]
        exact last
      · intro w h
        rcases List.mem_cons.mp h with rfl | rest
        · exact ⟨fits, Nat.le_refl _⟩
        · have := bounds w rest
          omega
    · have eq : width = target := by omega
      simp [eq]

-- Exactly ceil((width - target) / step) removals, plus one final
-- scored model per fold. A short last step costs one whole fit.
theorem removal_count (target step width : Nat) (positive : 0 < step) (fits : target ≤ width) :
    (reductions target step width).length = (width - target + step - 1) / step := by
  suffices bounds : width - target ≤ (reductions target step width).length * step ∧
      (reductions target step width).length * step < width - target + step by
    symm
    apply Nat.div_eq_of_lt_le (by omega)
    rw [Nat.succ_mul]
    omega
  induction width using Nat.strongRecOn with
  | ind width ih =>
    rw [reductions]
    split
    · let next := max target (width - step)
      have smaller : next < width := by unfold next; omega
      have bounds := ih next smaller (Nat.le_max_left _ _)
      simp only [List.length_cons, Nat.succ_mul]
      by_cases final : width - step ≤ target
      · have stop : reductions target step target = [] := by rw [reductions]; simp
        rw [Nat.max_eq_left final, stop, List.length_nil, Nat.zero_mul]
        omega
      · unfold next at bounds
        omega
    · simp; omega

-- Only a visited width gives this prefix guarantee. For example, when
-- step is two, fitting five columns down to four forces a different cut.
theorem width_prefix (target step width w : Nat) (positive : 0 < step)
    (fits : target ≤ width) (seen : w ∈ width :: reductions target step width) :
    reductions w step width <+: reductions target step width := by
  induction width using Nat.strongRecOn with
  | ind width ih =>
    rcases List.mem_cons.mp seen with eq | later
    · subst w
      rw [reductions]
      simp
    rw [reductions] at later ⊢
    split at later
    · rename_i running
      let next := max target (width - step)
      have smaller : next < width := by unfold next; omega
      obtain ⟨lo, hi⟩ := (width_path target step next positive (Nat.le_max_left _ _)).2.2 w later
      obtain ⟨tail, same⟩ := ih next smaller (Nat.le_max_left _ _) later
      have start : w < width ∧ 0 < step := by omega
      have first : max w (width - step) = next := by unfold next at *; omega
      refine ⟨tail, ?_⟩
      conv => rhs; rw [reductions, ite_eq_left running]
      rw [ite_eq_left start]
      simp only [first, List.cons_append]
      exact congrArg (next :: ·) same
    · contradiction

-- The callback returns an ordering of the CURRENT compact columns, not
-- a single ranking to reuse after the other predictors change.
abbrev Importance := List Nat → Nat → Nat

def advance (weight : Importance) (s : State) (width : Nat) : State :=
  prune s (fun j => weight s.ids (s.ids.idxOf j)) (s.ids.length - width)

private theorem path_invariant (weight : Importance) (p : Nat) (s : State) (rest : List Nat)
    (valid : Valid p s) (decreasing : (s.ids.length :: rest).Pairwise (· > ·)) :
    let path := rest.scanl (advance weight) s
    path.map (fun t => t.ids.length) = s.ids.length :: rest ∧ ∀ t ∈ path, Valid p t := by
  induction rest generalizing s with
  | nil => simp [valid]
  | cons width rest ih =>
    have ⟨head, tail⟩ := List.pairwise_cons.mp decreasing
    have smaller := head width (by simp)
    have ok : Valid p (advance weight s width) := prune_valid p s _ _ valid (by omega) (by omega)
    have size : (advance weight s width).ids.length = width := by
      unfold advance
      have eq := prune_width s (fun j => weight s.ids (s.ids.idxOf j)) (s.ids.length - width)
        (valid.increasing.imp Nat.ne_of_lt) (by omega)
      omega
    obtain ⟨lengths, states⟩ := ih _ ok (by rw [size]; exact tail)
    simp only [List.scanl_cons, List.map_cons, lengths, size]
    exact ⟨trivial, fun t ht => (List.mem_cons.mp ht).elim (fun e => e.symm ▸ valid) (states _)⟩

def stages (weight : Importance) (p target step : Nat) :=
  (reductions target step p).scanl (advance weight) (initial p)

-- Each fold may have a different weight function. The path still gives
-- exactly the advertised widths, ranks and ordered original IDs at every
-- stage, including the full-data result at the requested target.
theorem elimination_path (weight : Importance) (p target step : Nat)
    (positive : 0 < step) (fits : target ≤ p) :
    let path := stages weight p target step
    path.map (fun t => t.ids.length) = p :: reductions target step p ∧
      (∀ t ∈ path, Valid p t) ∧
      ((reductions target step p).foldl (advance weight) (initial p)).ids.length = target := by
  have initialOK : Valid p (initial p) :=
    ⟨List.pairwise_lt_range, fun _ => List.mem_range.mp, by simp [initial],
      by simp [initial, Nat.add_comm]⟩
  obtain ⟨decreasing, last, _⟩ := width_path target step p positive fits
  obtain ⟨lengths, states⟩ := path_invariant weight p (initial p) (reductions target step p)
    initialOK (by simpa [initial] using decreasing)
  rw [show (initial p).ids.length = p by simp [initial]] at lengths
  refine ⟨lengths, states, ?_⟩
  rw [← lengths, List.getLast?_map, List.getLast?_scanl] at last
  exact Option.some.inj last

private theorem age (weight : Importance) (s : State) (j : Nat) (later : List Nat)
    (out : 1 < s.rank j) :
    (later.foldl (advance weight) s).rank j = s.rank j + later.length := by
  induction later generalizing s with
  | nil => simp
  | cons w ws ih =>
    have next : (advance weight s w).rank j = s.rank j + 1 := by simp [advance, prune, out]
    rw [List.foldl_cons, ih _ (by omega), next, List.length_cons]
    omega

-- A column removed in this round has final rank two plus the number
-- of later removals, irrespective of the later weights or step sizes.
theorem removal_rank (weight : Importance) (p : Nat) (s : State) (w j : Nat) (later : List Nat)
    (valid : Valid p s) (was : j ∈ s.ids) (gone : j ∉ (advance weight s w).ids) :
    (later.foldl (advance weight) (advance weight s w)).rank j = 2 + later.length := by
  have one := (valid.selected j (valid.bounds j was)).mp was
  have two : (advance weight s w).rank j = 2 := by
    simp [advance, prune, was, one] at gone ⊢
    exact gone
  rw [age _ _ _ _ (by omega), two]

-- RFECV scans totals in ascending width order. The earliest maximum
-- therefore has the fewest columns among all maximizing widths.
theorem cv_width (p target step : Nat) (score : Nat → Int) (positive : 0 < step)
    (fits : target ≤ p) :
    let widths := (p :: reductions target step p).reverse
    let best := Selection.bestIndex score widths.length
    ∃ w, widths[best]? = some w ∧ target ≤ w ∧ w ≤ p ∧
      (∀ i v, widths[i]? = some v → score i ≤ score best ∧ (score i = score best → w ≤ v)) ∧
      reductions w step p <+: reductions target step p := by
  intro widths best
  obtain ⟨down, _, bounds⟩ := width_path target step p positive fits
  have up : widths.Pairwise (· < ·) := List.pairwise_reverse.mpr down
  obtain ⟨inside, wins⟩ := Selection.best_index score widths.length (by simp [widths])
  have seen := List.mem_reverse.mp (List.getElem_mem (l := widths) inside)
  refine ⟨_, List.getElem?_eq_getElem inside, (bounds _ seen).1, (bounds _ seen).2, ?_,
    width_prefix target step p _ positive fits seen⟩
  intro i v read
  obtain ⟨hi, rfl⟩ := List.getElem?_eq_some_iff.mp read
  refine ⟨(wins i hi).1, fun tied => ?_⟩
  rcases Nat.eq_or_lt_of_le ((wins i hi).2 tied) with eq | lt
  · subst i; exact Nat.le_refl _
  · exact Nat.le_of_lt (up.rel_getElem_of_lt inside hi lt)

-- Reusing a path at a visited width agrees with a fresh shorter run
-- given the same data and deterministic callback. Full-data refitting
-- has a different callback from any of the training folds.
theorem refit_prefix (weight : Importance) (p target step w : Nat)
    (positive : 0 < step) (fits : target ≤ p) (seen : w ∈ p :: reductions target step p) :
    stages weight p w step <+: stages weight p target step := by
  obtain ⟨tail, eq⟩ := width_prefix target step p w positive fits seen
  unfold stages
  rw [← eq, List.scanl_append]
  exact ⟨_, rfl⟩

-- A scan of the rank-one bitmap reconstructs the original column list,
-- in order. This also relates Rust's retained indices to flatnonzero
-- on a Python support mask with the same membership.
theorem rank_mask (p : Nat) (s : State) (valid : Valid p s) :
    s.ids = (List.range p).filter (fun j => s.rank j == 1) := by
  have perm : s.ids.Perm ((List.range p).filter (fun j => s.rank j == 1)) := by
    apply (List.perm_ext_iff_of_nodup (valid.increasing.imp Nat.ne_of_lt)
      (List.nodup_range.filter _)).mpr
    intro j
    simp only [List.mem_filter, List.mem_range, beq_iff_eq]
    exact ⟨fun h => ⟨valid.bounds j h, (valid.selected j (valid.bounds j h)).mp h⟩,
      fun h => (valid.selected j h.1).mpr h.2⟩
  exact perm.eq_of_pairwise (by intros; omega) valid.increasing (List.pairwise_lt_range.filter _)

-- cv_results_ records snapshots in ascending width order. Looking up
-- a width there gives exactly the mask AND ranks from stopping a fresh
-- elimination at that width on the same training rows.
theorem cv_snapshot (weight : Importance) (p target step i w : Nat)
    (positive : 0 < step) (fits : target ≤ p)
    (slot : (p :: reductions target step p).reverse[i]? = some w) :
    let fitted := (reductions w step p).foldl (advance weight) (initial p)
    (stages weight p target step).reverse[i]? = some fitted ∧
      fitted.ids.length = w ∧ fitted.ids = (List.range p).filter (fun j => fitted.rank j == 1) := by
  intro fitted
  have seen := List.mem_reverse.mp (List.mem_of_getElem? slot)
  obtain ⟨down, _, bounds⟩ := width_path target step p positive fits
  have size := (elimination_path weight p w step positive (bounds w seen).2).2.2
  have here : fitted ∈ stages weight p w step := List.mem_of_getLast? List.getLast?_scanl
  have member := (refit_prefix weight p target step w positive fits seen).mem here
  obtain ⟨sizes, valid, _⟩ := elimination_path weight p target step positive fits
  obtain ⟨j, read⟩ := List.mem_iff_getElem?.mp (List.mem_reverse.mpr member)
  have key : (p :: reductions target step p).reverse[j]? = some w := by
    rw [← sizes, ← List.map_reverse, List.getElem?_map, read]
    exact congrArg some size
  have unique : (p :: reductions target step p).reverse.Nodup := by
    exact ((List.pairwise_reverse (R := fun a b => a < b)).mpr down).imp Nat.ne_of_lt
  have same := (List.Nodup.getElem?_inj (List.getElem?_eq_some_iff.mp slot).choose unique).mp
    (slot.trans key.symm)
  exact ⟨by rw [same]; exact read, size, rank_mask _ _ (valid _ member)⟩

end Elimination
