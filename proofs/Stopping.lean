import Histogram

namespace Stopping

-- Histogram boosting. Entry 0 is the baseline. The loss and the already
-- rounded cutoff for each pivot can be placed on a common integer scale.
-- No algebraic rearrangement of a floating-point subtraction is needed.
abbrev Loss := Nat → Int
abbrev Cut := Int → Int

def history (loss : Loss) (stage : Nat) := (List.range (stage+1)).map loss

def window (cut : Cut) (patience : Nat) (xs : List Int) : Bool :=
  if patience < xs.length then
    let pivot := xs.length - patience - 1
    let limit := cut (xs[pivot]?.getD 0)
    (xs.drop (pivot+1)).all fun v => decide (limit ≤ v)
  else false

-- Independent specification starting at a pivot and looking forward.
-- A single strict improvement anywhere in the next p stages suffices.
def Blocked (loss : Loss) (cut : Cut) (p pivot : Nat) : Prop :=
  ∀ j, pivot < j → j ≤ pivot + p → cut (loss pivot) ≤ loss j

theorem window_slice (loss : Loss) (p pivot : Nat) :
    let xs := history loss (pivot+p)
    let start := xs.length - p - 1
    start = pivot ∧ xs[start]? = some (loss pivot) ∧
      xs.drop (start+1) = (List.range' (pivot+1) p).map loss ∧
      (xs.drop (start+1)).length = p := by
  intro xs start
  have eq : start = pivot := by simp [start, xs, history]; omega
  have room : pivot < pivot + p + 1 := by omega
  have suffix : xs.drop (pivot+1) = (List.range' (pivot+1) p).map loss := by
    unfold xs history
    rw [← List.map_drop, List.range_eq_range', List.drop_range']
    simp only [Nat.mul_one, Nat.zero_add, show pivot + p + 1 - (pivot+1) = p by omega]
  rw [eq, suffix]
  simp [xs, history, List.getElem?_range room]

theorem window_test (loss : Loss) (cut : Cut) (p stage : Nat) :
    window cut p (history loss stage) = true ↔
      ∃ pivot, stage = pivot + p ∧ Blocked loss cut p pivot := by
  by_cases full : p ≤ stage
  · obtain ⟨pivot, rfl⟩ : ∃ pivot, stage = pivot + p :=
      ⟨stage - p, (Nat.sub_add_cancel full).symm⟩
    obtain ⟨_, hit, suffix, _⟩ := window_slice loss p pivot
    have room : p < (history loss (pivot + p)).length := by simp [history]; omega
    rw [window, ite_eq_left room]
    dsimp only
    rw [hit, suffix, List.all_eq_true]
    simp only [Option.getD_some, decide_eq_true_eq, List.mem_map, List.mem_range',
      Nat.one_mul, Nat.add_right_cancel_iff]
    constructor
    · intro all
      refine ⟨pivot, rfl, ?_⟩
      intro j lo hi
      exact all (loss j) ⟨j, ⟨j - (pivot+1), by omega, by omega⟩, rfl⟩
    · rintro ⟨b, rfl, blocked⟩ _ ⟨j, ⟨d, hd, rfl⟩, rfl⟩
      exact blocked _ (by omega) (by omega)
  · have short : ¬p < (history loss stage).length := by simp [history]; omega
    rw [window, ite_eq_right short]
    exact iff_of_false (by decide) (by rintro ⟨i, h, _⟩; omega)

-- Python reports scores = -loss. A higher score wins. This formulation
-- requires only the indicated relation between the two computed cutoffs.
theorem negative_scores (loss : Loss) (cut scoreCut : Cut) (p pivot : Nat)
    (opposite : scoreCut (-(loss pivot)) = -(cut (loss pivot))) :
    window cut p (history loss (pivot+p)) = true ↔
      ¬∃ j, pivot < j ∧ j ≤ pivot+p ∧ scoreCut (-(loss pivot)) < -(loss j) := by
  rw [window_test, opposite]
  simp only [Nat.add_right_cancel_iff, exists_eq_left', Blocked]
  constructor
  · rintro h ⟨j, lo, hi, better⟩
    have := h j lo hi
    omega
  · intro none j lo hi
    exact Int.le_of_not_gt (fun h => none ⟨j, lo, hi, by omega⟩)

theorem tolerance_tie (loss : Loss) (cut : Cut) (p pivot j : Nat)
    (lo : pivot < j) (hi : j ≤ pivot+p)
    (best : ∀ i, pivot < i → i ≤ pivot+p → loss j ≤ loss i) :
    window cut p (history loss (pivot+p)) = true ↔ cut (loss pivot) ≤ loss j := by
  rw [window_test]
  simp only [Nat.add_right_cancel_iff, exists_eq_left']
  exact ⟨fun h => h j lo hi, fun h i a b => Int.le_trans h (best i a b)⟩

-- After iteration i (zero based), the code tests a history of length
-- i + 2. The first successful test ends the loop *after* the entire stage.
def trigger (enabled : Bool) (loss : Loss) (cut : Cut) (p cap : Nat) :=
  (List.range cap).find? fun i => enabled && window cut p (history loss (i+1))

def stages (enabled : Bool) (loss : Loss) (cut : Cut) (p cap : Nat) :=
  ((trigger enabled loss cut p cap).map Nat.succ).getD cap

def early (enabled : Bool) (loss : Loss) (cut : Cut) (p cap : Nat) :=
  (trigger enabled loss cut p cap).any fun i => decide (i+1 < cap)

theorem stage_bounds (enabled : Bool) (loss : Loss) (cut : Cut) (p cap : Nat) :
    let n := stages enabled loss cut p cap
    min p cap ≤ n ∧ n ≤ cap ∧ (0 < cap → 0 < n) ∧
      (early enabled loss cut p cap = true ↔ n < cap) := by
  unfold early stages
  cases h : trigger enabled loss cut p cap with
  | none => simp [Nat.min_le_right]
  | some i =>
    obtain ⟨test, inside, _⟩ := List.find?_range_eq_some.mp h
    obtain ⟨_, hit⟩ := Bool.and_eq_true_iff.mp test
    obtain ⟨pivot, eq, _⟩ := (window_test _ _ _ _).mp hit
    have := List.mem_range.mp inside
    simp only [Option.map_some, Option.getD_some, Option.any_some, decide_eq_true_eq]
    exact ⟨by omega, by omega, by omega, trivial⟩

-- Independent first-window specification. It includes the baseline pivot,
-- any interior pivot, and a first hit at the cap even though that is not early.
theorem first_window (loss : Loss) (cut : Cut) (p cap pivot : Nat) (positive : 0 < p) :
    trigger true loss cut p cap = some (pivot+p-1) ↔
      pivot+p ≤ cap ∧ Blocked loss cut p pivot ∧
        ∀ i < pivot, ¬Blocked loss cut p i := by
  simp only [trigger, List.find?_range_eq_some, Bool.true_and, List.mem_range,
    Bool.not_eq_true', window_test]
  constructor
  · rintro ⟨⟨j, h, failed⟩, lim, before⟩
    have same : j = pivot := by omega
    subst j
    refine ⟨by omega, failed, ?_⟩
    intro i hi bad
    exact Bool.eq_false_iff.mp (before (i+p-1) (by omega))
      ((window_test _ _ _ _).mpr ⟨i, by omega, bad⟩)
  · rintro ⟨lim, failed, before⟩
    refine ⟨⟨pivot, by omega, failed⟩, by omega, ?_⟩
    intro j hj
    apply Bool.eq_false_iff.mpr
    intro h
    obtain ⟨i, eq, bad⟩ := (window_test _ _ _ _).mp h
    exact before i (by omega) bad

-- A fit lasts beyond stage t iff there is still budget and every complete
-- window through t contained a strict improvement (or monitoring is off).
theorem still_running (enabled : Bool) (loss : Loss) (cut : Cut) (p cap t : Nat)
    (positive : 0 < p) :
    t < stages enabled loss cut p cap ↔
      t < cap ∧ (enabled = true → ∀ i, i + p ≤ t → ¬Blocked loss cut p i) := by
  unfold stages
  cases h : trigger enabled loss cut p cap with
  | none =>
    have clear := List.find?_range_eq_none.mp h
    simp only [Option.map_none, Option.getD_none]
    refine ⟨fun ht => ⟨ht, ?_⟩, And.left⟩
    intro on i hi bad
    have miss := clear (i+p-1) (by omega)
    have hit := (window_test loss cut p (i+p-1+1)).mpr ⟨i, by omega, bad⟩
    simp [on, hit] at miss
  | some j =>
    obtain ⟨hit, inside, clear⟩ := List.find?_range_eq_some.mp h
    obtain ⟨on, test⟩ := Bool.and_eq_true_iff.mp hit
    obtain ⟨pivot, eq, blocked⟩ := (window_test _ _ _ _).mp test
    have := List.mem_range.mp inside
    simp only [Option.map_some, Option.getD_some]
    constructor
    · intro ht
      refine ⟨by omega, ?_⟩
      intro _ i hi bad
      have miss := clear (i+p-1) (by omega)
      have failed := (window_test loss cut p (i+p-1+1)).mpr ⟨i, by omega, bad⟩
      simp [on, failed] at miss
    · rintro ⟨_, before⟩
      have : ¬pivot+p ≤ t := fun h => before on pivot h blocked
      omega

private theorem extent {a b : Nat} (same : ∀ t, t < a ↔ t < b) : a = b := by
  have := same a
  have := same b
  omega

-- These comparisons hold for the same stage sequence. Changing the
-- split, the updates, or the random stream can change the losses.
theorem cap_prefix (enabled : Bool) (loss : Loss) (cut : Cut) (p small big : Nat)
    (positive : 0 < p) (le : small ≤ big) :
    stages enabled loss cut p small = min small (stages enabled loss cut p big) := by
  apply extent
  intro t
  rw [Nat.lt_min, still_running _ _ _ _ _ _ positive, still_running _ _ _ _ _ _ positive]
  exact ⟨fun h => ⟨h.1, Nat.lt_of_lt_of_le h.1 le, h.2⟩, fun h => ⟨h.1, h.2.2⟩⟩

theorem longer_patience (enabled : Bool) (loss : Loss) (cut : Cut) (p q cap : Nat)
    (positive : 0 < p) (longer : p ≤ q) :
    stages enabled loss cut p cap ≤ stages enabled loss cut q cap := by
  apply Nat.le_of_not_lt
  intro h
  obtain ⟨room, running⟩ := (still_running _ _ _ _ _ _ positive).mp h
  apply Nat.lt_irrefl (stages enabled loss cut q cap)
  apply (still_running _ _ _ _ _ _ (by omega)).mpr
  refine ⟨room, ?_⟩
  intro active i inside blocked
  exact running active i (by omega) (fun j lo hi => blocked j lo (by omega))

-- A larger tolerance lowers the cutoff. This only needs pointwise order
-- on the rounded cutoffs, not exact subtraction.
theorem lower_cutoff (enabled : Bool) (loss : Loss) (low high : Cut) (p cap : Nat)
    (positive : 0 < p) (ordered : ∀ i < cap, low (loss i) ≤ high (loss i)) :
    stages enabled loss low p cap ≤ stages enabled loss high p cap := by
  apply Nat.le_of_not_lt
  intro h
  obtain ⟨room, running⟩ := (still_running _ _ _ _ _ _ positive).mp h
  apply Nat.lt_irrefl (stages enabled loss high p cap)
  apply (still_running _ _ _ _ _ _ positive).mpr
  refine ⟨room, ?_⟩
  intro active i inside blocked
  exact running active i inside
    (fun j lo hi => Int.le_trans (ordered i (by omega)) (blocked j lo hi))

-- Guard the branch before crossing the Python/usize boundary. Even the
-- presence or absence of a trigger on the final stage is preserved.
theorem bounded_patience (enabled : Bool) (loss : Loss) (cut : Cut) (p cap : Nat) :
    trigger enabled loss cut (min p (cap+1)) cap = trigger enabled loss cut p cap ∧
      stages enabled loss cut (min p (cap+1)) cap = stages enabled loss cut p cap := by
  suffices same : trigger enabled loss cut (min p (cap+1)) cap = trigger enabled loss cut p cap by
    exact ⟨same, by rw [stages, stages, same]⟩
  by_cases short : p ≤ cap+1
  · rw [Nat.min_eq_left short]
  have never (q : Nat) (large : cap < q) : trigger enabled loss cut q cap = none := by
    apply List.find?_range_eq_none.mpr
    intro i hi
    have before : ¬q < (history loss (i+1)).length := by simp [history]; omega
    simp [window, before]
  rw [never _ (by omega), never p (by omega)]

-- The type of the count in Python matters: positive integer counts need
-- not fit when the split is disabled, whereas fractions must lie in (0,1).
def active (flag : Option Bool) (n : Nat) := flag.getD (decide (10000 < n))

-- With validation_fraction = k, aim for min(k,n) - 1/2 rows. Model the
-- computed product fraction * n in units of 1 / (2 * scale) rows.
-- Absolute error below half a row suffices, including when k ≥ n.
theorem integer_holdout (flag : Option Bool) (n k scale product : Nat)
    (rows : 0 < n) (count : 0 < k) (units : 0 < scale)
    (close : let center := (2 * min k n - 1) * scale
             product < center + scale ∧ center < product + scale) :
    let held := (product + (2*scale - 1)) / (2*scale)
    0 < product ∧ product < n * (2*scale) ∧ held = min k n ∧
      ((active flag n = true → held < n) ↔ (active flag n = false ∨ k < n)) := by
  intro held
  let m := min k n
  have positive : 0 < m := Nat.lt_min.mpr ⟨count, rows⟩
  have center : (2*m-1)*scale + scale = m * (2*scale) := by
    rw [← Nat.succ_mul, Nat.succ_eq_add_one, Nat.sub_add_cancel (show 1 ≤ 2*m by omega),
      Nat.mul_comm 2 m, Nat.mul_assoc]
  change product < (2*m-1)*scale + scale ∧ (2*m-1)*scale < product + scale at close
  have within := Nat.mul_le_mul_right (2*scale) (show m ≤ n from Nat.min_le_right _ _)
  have atLeast := Nat.mul_le_mul_right scale (show 1 ≤ 2*m-1 by omega)
  rw [Nat.one_mul] at atLeast
  have round : held = m := by
    apply Nat.div_eq_of_lt_le
    · omega
    · rw [Nat.add_mul m 1, Nat.one_mul]; omega
  refine ⟨by omega, by omega, round, ?_⟩
  cases active flag n <;> simp [round, m] <;> omega

-- Choose the monitored history once, before scanning. A training-only
-- pass still records the baseline in Rust. Python exposes negative losses
-- only for monitored histories.
def monitored (enabled : Bool) (train : Loss) (held : Option Loss) (cut : Cut) (p cap : Nat) :=
  stages enabled (held.getD train) cut p cap

def scores (enabled : Bool) (loss : Loss) (n : Nat) :=
  if enabled then (history loss n).map (fun v => -v) else []

theorem monitoring_mode (train valid : Loss) (cut : Cut) (p cap : Nat) :
    monitored false train none cut p cap = cap ∧ scores false train cap = [] ∧
    monitored true train none cut p cap = stages true train cut p cap ∧
    monitored true train (some valid) cut p cap = stages true valid cut p cap ∧
    (∀ other, monitored true other (some valid) cut p cap =
      monitored true train (some valid) cut p cap) := by
  have no : trigger false train cut p cap = none :=
    List.find?_range_eq_none.mpr (by simp)
  simp [monitored, stages, no, scores]

theorem history_prefix (loss : Loss) (n cap : Nat) (bound : n ≤ cap) :
    history loss n = (history loss cap).take (n+1) ∧
    (scores true loss n).length = n+1 ∧
    ∀ j ≤ n, (scores true loss n)[j]? = some (-(loss j)) := by
  refine ⟨?_, by simp [scores, history], ?_⟩
  · rw [history, history, ← List.map_take, List.take_range, Nat.min_eq_left (by omega)]
  · intro j hj
    simp only [scores, ↓reduceIte, history, List.getElem?_map,
      List.getElem?_range (show j < n+1 by omega), Option.map_some]

-- A total loss function is convenient for specifying the first window,
-- but no value beyond the actual stopping stage can affect the result.
theorem observed_prefix (enabled : Bool) (loss other : Loss) (cut : Cut) (p cap : Nat)
    (same : ∀ j ≤ stages enabled loss cut p cap, other j = loss j) :
    trigger enabled other cut p cap = trigger enabled loss cut p cap := by
  have agree (i : Nat) (hi : i < stages enabled loss cut p cap) :
      history other (i+1) = history loss (i+1) := by
    apply List.map_congr_left
    intro j hj
    have := List.mem_range.mp hj
    exact same j (by omega)
  unfold stages at agree
  cases h : trigger enabled loss cut p cap with
  | none =>
    rw [h] at agree
    apply List.find?_range_eq_none.mpr
    intro i hi
    rw [agree i hi]
    exact List.find?_range_eq_none.mp h i hi
  | some i =>
    rw [h] at agree
    obtain ⟨found, inside, before⟩ := List.find?_range_eq_some.mp h
    apply List.find?_range_eq_some.mpr
    refine ⟨?_, inside, ?_⟩
    · rw [agree i (Nat.lt_succ_self i)]
      exact found
    · intro j hj
      rw [agree j (Nat.lt_succ_of_lt hj)]
      exact before j hj

-- The baseline is not a tree. Enumerate complete groups of `width`
-- trees, indexed by (zero-based iteration, class). Capping after a
-- complete iteration cannot leave a partial multiclass group.
abbrev TreeId := Nat × Nat

def group (width s : Nat) := (List.range width).map (fun j => (s,j))
def trees (width n : Nat) := (List.range n).flatMap (group width)

private theorem tree_count (width n : Nat) : (trees width n).length = n * width := by
  simp only [trees, List.length_flatMap, group, List.length_map, List.length_range,
    List.map_const', List.sum_replicate_nat]

theorem retained_trees (enabled : Bool) (loss : Loss) (cut : Cut) (p cap width : Nat)
    (nonzero : 0 < width) :
    let n := stages enabled loss cut p cap
    let saved := trees width n
    saved = (trees width cap).take (n * width) ∧ saved.length / width = n ∧
      saved.length % width = 0 := by
  intro n saved
  have bound : n ≤ cap := (stage_bounds enabled loss cut p cap).2.1
  have keep : saved = (trees width cap).take (n * width) := by
    have longer : List.range cap =
        List.range n ++ (List.range (cap - n)).map (fun j => n+j) := by
      rw [← List.range_add, Nat.add_sub_of_le bound]
    rw [trees, longer, List.flatMap_append]
    exact (List.take_left' (tree_count width n)).symm
  exact ⟨keep, by rw [show saved.length = _ from tree_count width n, Nat.mul_div_cancel _ nonzero],
    by rw [show saved.length = _ from tree_count width n, Nat.mul_mod_left]⟩

variable {S : Type}

-- `step` can update an entire score matrix. Keep the order of additions:
-- no associativity assumption, even when an output is updated many times.
def predictions (step : S → TreeId → S) (init : S) (width n : Nat) :=
  ((List.range n).scanl (fun state i => (group width i).foldl step state) init).drop 1

theorem staged_output (step : S → TreeId → S) (init : S) (width n : Nat) :
    (predictions step init width n).length = n ∧
    ∀ i < n, (predictions step init width n)[i]? =
      some ((trees width (i+1)).foldl step init) := by
  refine ⟨by simp [predictions], ?_⟩
  intro i hi
  have room : i + 1 ≤ n := hi
  rw [predictions, List.getElem?_drop, Nat.add_comm 1 i, List.getElem?_scanl, List.length_range,
    ite_eq_left room, List.take_range, Nat.min_eq_left room, trees, List.foldl_flatMap]

-- Use the actual packed tiling of the retained forest. Its final
-- prediction agrees with the last stage, even if a tile cuts a group.
theorem final_prediction (enabled : Bool) (loss : Loss) (cut : Cut) (p cap width : Nat)
    (budget : 0 < cap) (nonzero : 0 < width) (step : S → TreeId → S) (init : S) :
    let n := stages enabled loss cut p cap
    let count := n * width
    let blocks := (List.range (count/64)).flatMap (fun b => Histogram.tile 64 width b 64)
    let tail := Histogram.tile 64 width (count/64) (count%64)
    (predictions step init width n).getLast? = some ((blocks ++ tail).foldl step init) := by
  intro n count blocks tail
  have positive : 0 < n := (stage_bounds enabled loss cut p cap).2.2.1 budget
  have packed : blocks ++ tail = trees width n := by
    apply Histogram.tree_order width n _ _ nonzero
    rw [Nat.mul_comm, Nat.div_add_mod]
  obtain ⟨len, read⟩ := staged_output step init width n
  rw [List.getLast?_eq_getElem?, len, read _ (by omega), Nat.sub_add_cancel positive, packed]

end Stopping
