import HashRows
import TargetSplits

namespace ClassRuns

open Stratified Selection

-- The same stable grouping as a hash bucket, with the class as key and
-- the entire list of row numbers retained instead of a reduced value.
def grouped (n : Nat) (label : Nat → Nat) :=
  HashRows.buckets label id (List.range n)

def first (rows : List Nat) := rows.headD 0

def visit (n : Nat) (label : Nat → Nat) :=
  ((grouped n label).map Prod.snd).mergeSort fun a b => decide (first a ≤ first b)

variable {n k : Nat} {label : Nat → Nat} {rows : List Nat}

theorem class_run (n : Nat) (label : Nat → Nat) (c : Nat) (xs : List Nat) :
    (c, xs) ∈ grouped n label ↔ xs = groupRows n label c ∧ xs ≠ [] := by
  have unique := (HashRows.ordered label id (List.range n)).imp Nat.ne_of_lt
  rw [grouped, ← ParameterTable.binding unique, HashRows.bucket]
  change (if groupRows n label c = [] then none else some (groupRows n label c)) = some xs ↔ _
  split <;> grind

theorem grouped_perm (n : Nat) (label : Nat → Nat) :
    ((grouped n label).map Prod.snd).Perm (classes n label) := by
  have keys : ((grouped n label).map Prod.fst).Perm ((List.range n).map label).eraseDups := by
    apply (List.perm_ext_iff_of_nodup
      ((HashRows.ordered label id (List.range n)).imp Nat.ne_of_lt) (distinct_keys _)).mpr
    intro c
    rw [HashRows.occupied, List.mem_eraseDups, List.mem_map]
  have recover : (grouped n label).map Prod.snd =
      ((grouped n label).map Prod.fst).map (groupRows n label) := by
    rw [List.map_map]
    apply List.map_congr_left
    rintro ⟨c, xs⟩ hit
    exact ((class_run ..).mp hit).1
  rw [recover]
  exact keys.map _

-- Independent encounter order on any increasing subsequence of rows.
private def encounter (label : Nat → Nat) (xs : List Nat) :=
  (xs.map label).eraseDups.map (HashRows.hits label xs)

private theorem head_in (hit : rows ∈ encounter label xs) :
    first rows ∈ xs ∧ HashRows.hits label xs (label (first rows)) = rows := by
  obtain ⟨c, mem, rfl⟩ := List.mem_map.mp hit
  obtain ⟨i, hi, rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp mem)
  have member : i ∈ HashRows.hits label xs (label i) := by simp [HashRows.hits, hi]
  have head : first (HashRows.hits label xs (label i)) ∈ HashRows.hits label xs (label i) := by
    cases h : HashRows.hits label xs (label i) with
    | nil => rw [h] at member; contradiction
    | cons => simp [first]
  obtain ⟨inside, eq⟩ := List.mem_filter.mp head
  exact ⟨inside, by rw [beq_iff_eq.mp eq]⟩

private theorem next_class (label : Nat → Nat) (i : Nat) (xs : List Nat) :
    encounter label (i :: xs) =
      (i :: HashRows.hits label xs (label i)) ::
        encounter label (xs.filter fun j => !(label j == label i)) := by
  simp only [encounter, List.map_cons, List.eraseDups_cons, List.filter_map, Function.comp_def]
  congr 1
  · simp [HashRows.hits]
  · apply List.map_congr_left
    intro c hc
    obtain ⟨j, member, rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp hc)
    have ne := (List.mem_filter.mp member).2
    simp only [Bool.not_eq_true', beq_eq_false_iff_ne] at ne
    simp only [HashRows.hits, List.filter_cons, List.filter_filter,
      beq_eq_false_iff_ne.mpr (Ne.symm ne), Bool.false_eq_true, ↓reduceIte]
    apply List.filter_congr
    intro a _
    apply Bool.eq_iff_iff.mpr
    simp
    grind

private theorem encounter_order (label : Nat → Nat) (xs : List Nat) (sorted : xs.Pairwise (· < ·)) :
    (encounter label xs).Pairwise fun a b => first a < first b := by
  cases xs with
  | nil => simp [encounter]
  | cons i xs =>
    obtain ⟨before, tail⟩ := List.pairwise_cons.mp sorted
    rw [next_class, List.pairwise_cons]
    refine ⟨fun g hg => before _ (List.mem_filter.mp (head_in hg).1).1,
      encounter_order label _ (tail.filter _)⟩
termination_by xs.length
decreasing_by
  subst_vars
  exact Nat.lt_succ_of_le (List.length_filter_le _ _)

-- Sorting runs by their head restores not just class counts but the
-- exact order of calls to shuffle, including all the rows within a tie.
theorem visit_order (n : Nat) (label : Nat → Nat) :
    visit n label = classes n label := by
  have perm : (visit n label).Perm (classes n label) :=
    (List.mergeSort_perm ..).trans (grouped_perm n label)
  have sorted : (visit n label).Pairwise fun a b => first a ≤ first b := by
    simpa [visit] using List.pairwise_mergeSort
      (le := fun a b => decide (first a ≤ first b)) (by simp; omega) (by simp; omega)
      ((grouped n label).map Prod.snd)
  refine perm.eq_of_pairwise ?_ sorted
    ((encounter_order label (List.range n) List.pairwise_lt_range).imp Nat.le_of_lt)
  intro a b ha hb ab ba
  have left := (head_in (label := label) (xs := List.range n) (perm.subset ha)).2
  have right := (head_in (label := label) (xs := List.range n) hb).2
  rw [Nat.le_antisymm ab ba, right] at left
  exact left.symm

-- Ranks in a compact vocabulary need not be globally injective: an
-- unobserved key can have the same insertion point as a known one.
-- All that matters to this loop is equality on actual row pairs.
def SameClasses (n : Nat) (x y : Nat → Nat) :=
  ∀ i < n, ∀ j < n, x i = x j ↔ y i = y j

private theorem encounter_eq (x y : Nat → Nat) (xs : List Nat)
    (same : ∀ i ∈ xs, ∀ j ∈ xs, x i = x j ↔ y i = y j) :
    encounter x xs = encounter y xs := by
  cases xs with
  | nil => rfl
  | cons i xs =>
    have eq (j : Nat) (hj : j ∈ xs) : (x j == x i) = (y j == y i) := by
      rw [Bool.eq_iff_iff, beq_iff_eq, beq_iff_eq]
      exact same j (List.mem_cons_of_mem i hj) i List.mem_cons_self
    have rest : xs.filter (fun j => !(x j == x i)) = xs.filter (fun j => !(y j == y i)) :=
      List.filter_congr fun j hj => congrArg (!·) (eq j hj)
    rw [next_class, next_class, rest]
    have group : HashRows.hits x xs (x i) = HashRows.hits y xs (y i) := List.filter_congr eq
    rw [group]
    exact congrArg (List.cons _) (encounter_eq x y _ fun a ha b hb =>
      same a (List.mem_cons_of_mem _ (List.mem_filter.mp ha).1)
        b (List.mem_cons_of_mem _ (List.mem_filter.mp hb).1))
termination_by xs.length
decreasing_by
  subst_vars
  exact Nat.lt_succ_of_le (List.length_filter_le _ _)

theorem same_run {i j : Nat} (hi : i < n) (hj : j < n) (label : Nat → Nat) :
    (∃ g ∈ visit n label, i ∈ g ∧ j ∈ g) ↔ label i = label j := by
  rw [visit_order]
  constructor
  · rintro ⟨g, hg, a, b⟩
    obtain ⟨c, _, rfl⟩ := List.mem_map.mp hg
    simp [groupRows] at a b
    exact a.2.trans b.2.symm
  · intro eq
    exact ⟨_, (class_partition n label).2 i hi, by simp [groupRows, hi],
      by simp [groupRows, hj, eq]⟩

theorem visit_iff (n : Nat) (x y : Nat → Nat) :
    visit n x = visit n y ↔ SameClasses n x y := by
  constructor
  · intro same i hi j hj
    rw [← same_run hi hj, ← same_run hi hj, same]
  · intro same
    rw [visit_order, visit_order]
    exact encounter_eq x y (List.range n) fun i hi j hj =>
      same i (List.mem_range.mp hi) j (List.mem_range.mp hj)

theorem compact_visit {keys : List Nat} (sorted : keys.Pairwise (· < ·))
    (known : ∀ i < n, label i ∈ keys) :
    visit n (ClassColumns.slot keys ∘ label) = visit n label :=
  (visit_iff ..).mpr fun i hi j hj => LabelIdentity.slot_identity sorted (known i hi) (known j hj)

theorem visit_shape (n : Nat) (label : Nat → Nat) :
    let gs := visit n label
    gs.Nodup ∧ (∀ g ∈ gs, g ≠ []) ∧ gs.flatten.Perm (List.range n) := by
  rw [visit_order]
  refine ⟨(encounter_order label (List.range n) List.pairwise_lt_range).imp ?_, ?_,
    (class_partition n label).1⟩
  · intro a b h eq
    rw [eq] at h
    exact Nat.lt_irrefl _ h
  · rintro g hg
    obtain ⟨c, hc, rfl⟩ := List.mem_map.mp hg
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp hc)
    exact List.ne_nil_of_mem (a := i) (by simp [groupRows, hi])

-- The Python size gate precedes every shuffle. A single large enough
-- class suffices here; a small class need not cover every validation set.
theorem feasible (n k : Nat) (label : Nat → Nat) :
    (visit n label).any (fun g => decide (k ≤ g.length)) ↔
      ∃ i < n, k ≤ (groupRows n label (label i)).length := by
  rw [visit_order, List.any_eq_true]
  constructor
  · rintro ⟨g, hg, size⟩
    obtain ⟨c, hc, rfl⟩ := List.mem_map.mp hg
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp hc)
    exact ⟨i, List.mem_range.mp hi, of_decide_eq_true size⟩
  · rintro ⟨i, hi, size⟩
    exact ⟨_, (class_partition n label).2 i hi, decide_eq_true size⟩

-- Python keeps a running offset, takes residues, then sorts the local
-- IDs. Rust keeps only the cursor modulo k and emits its quotas directly.
def deals (s : Shuffle) (k offset : Nat) : List (List Nat) → List (Nat × Nat)
  | [] => []
  | g :: gs =>
    let values := (deal k offset g.length).mergeSort (fun a b => decide (a ≤ b))
    g.zip (s.apply g values) ++ deals s k (offset + g.length) gs

theorem same_writes (s : Shuffle) (hk : 2 ≤ k) (offset : Nat) (groups : List (List Nat)) :
    deals s k offset groups = writes s k (offset % k) groups := by
  induction groups generalizing offset with
  | nil => rfl
  | cons g gs ih =>
    rw [deals, writes, assignment_order _ _ _ hk, ih, Nat.mod_add_mod]

def assignments (s : Shuffle) (n k : Nat) (label : Nat → Nat) :=
  scatter (deals s k 0 (visit n label))

theorem same_ids (s : Shuffle) (hk : 2 ≤ k) (n : Nat) (label : Nat → Nat) :
    assignments s n k label = ids s n k label := by
  rw [assignments, visit_order, same_writes s hk, Nat.zero_mod]
  rfl

-- The order of the IDs read at this class's rows matters as well as
-- the counts, since swapping two IDs changes which targets a row sees.
theorem run_readback (s : Shuffle) (hk : 2 ≤ k) {left right : List (List Nat)}
    (atRun : visit n label = left ++ rows :: right) :
    let offset := left.flatten.length
    rows.map (assignments s n k label) =
      s.apply rows ((deal k offset rows.length).mergeSort (fun a b => decide (a ≤ b))) := by
  rw [visit_order] at atRun
  rw [same_ids s hk, (class_allocation s n k label hk left right rows atRun).1,
    assignment_order _ _ _ hk]

theorem run_sizes (s : Shuffle) (hk : 2 ≤ k) (fits : k ≤ n) (label : Nat → Nat)
    {f : Nat} (hf : f < k) :
    let split := CrossFit.stratified n (assignments s n k label) f
    split.test.length = Baselines.foldQuota n k f ∧
      split.train.length = n - Baselines.foldQuota n k f ∧
      0 < split.test.length ∧ 0 < split.train.length := by
  rw [same_ids s hk]
  exact fold_sizes s n k f label hk fits hf

-- A shared-stream class allocation and the explicit ascending train/test
-- lists which it induces agree in every original row.
theorem run_partition (s : Shuffle) (hk : 2 ≤ k) (fits : k ≤ n) (label : Nat → Nat) :
    let d := assignments s n k label
    TargetSplits.assign n (CrossFit.stratified n d) k =
      some (fun i => if i < n then d i else n) := by
  intro d
  apply TargetSplits.reconstruct hk
  · rw [show d = ids s n k label from same_ids s hk n label]
    exact (assigned_ids s n k label hk).1
  · intro f hf
    have pos := (run_sizes s hk fits label hf).2.2.1
    simpa [d, CrossFit.stratified] using pos

end ClassRuns
