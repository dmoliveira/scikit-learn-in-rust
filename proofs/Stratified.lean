import CrossFit
import Selection

namespace Stratified

open Baselines CrossFit Selection

-- The literal two branches of folds::stratified_ids. The small-class
-- path emits the wrapped part *first*, as the IDs must be in fold order
-- before the optional shuffle. The start is always below k.
def assignments (k start m : Nat) : List Nat :=
  if m < k then
    List.range (start + m - k) ++ List.range' start (min (start + m) k - start)
  else
    (List.range k).flatMap fun f =>
      List.replicate (foldQuota m k ((f + k - start) % k)) f

private theorem copies (k f : Nat) (size : Nat → Nat) :
    ((List.range k).flatMap (fun j => List.replicate (size j) j)).count f =
      if f < k then size f else 0 := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [List.range_succ, List.flatMap_append, List.count_append, ih]
    simp [List.count_replicate]
    grind

theorem assignment_count (k start m f : Nat) (hs : start < k) :
    (assignments k start m).count f =
      if f < k then foldQuota m k ((f + k - start) % k) else 0 := by
  unfold assignments
  split
  next small =>
    simp only [List.count_append, List.count_range, (List.nodup_range' 1).count,
      List.mem_range'_1]
    by_cases hf : f < k
    · have distance : (f + k - start) % k =
          if f < start then f + k - start else f - start := by
        split
        · exact Nat.mod_eq_of_lt (by omega)
        · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
          omega
      simp only [ite_eq_left hf, foldQuota, Nat.div_eq_of_lt small,
        Nat.mod_eq_of_lt small, distance]
      grind
    · grind
  next => exact copies k f _

-- A simpler specification: concatenate the class blocks, deal row
-- positions cyclically starting at zero, then sort each block's IDs.
def deal (k offset m : Nat) := (List.range' offset m).map fun i => i % k

private theorem deal_append (k offset n m : Nat) :
    deal k offset (n + m) = deal k offset n ++ deal k (offset + n) m := by
  unfold deal
  rw [← List.range'_append, List.map_append, Nat.one_mul]

theorem deal_count (k n f : Nat) (hk : 2 ≤ k) (hf : f < k) :
    (deal k 0 n).count f = foldQuota n k f := by
  induction n with
  | zero => simp [deal, foldQuota]
  | succ n ih =>
    have start := Nat.mod_lt n (by omega : 0 < k)
    have one : assignments k (n % k) 1 = [n % k] := by
      have lo : n % k + 1 - k = 0 := by omega
      have hi : min (n % k + 1) k - n % k = 1 := by omega
      simp [assignments, show 1 < k from hk, lo, hi]
    have last := assignment_count k _ 1 f start
    rw [one, ite_eq_left hf] at last
    rw [deal_append, List.count_append, ih, ← stratified_quota n 1 k f hf, ← last]
    simp [deal]

-- The offset advances across class boundaries. Matching counts for
-- all f also rules out a phantom ID ≥ k in either branch.
theorem assignment_perm (k n m : Nat) (hk : 2 ≤ k) :
    (assignments k (n % k) m).Perm (deal k n m) := by
  have start := Nat.mod_lt n (by omega : 0 < k)
  apply List.perm_iff_count.mpr
  intro f
  rw [assignment_count k _ _ _ start]
  split
  next hf =>
    have total := deal_count k (n + m) f hk hf
    rw [deal_append, Nat.zero_add, List.count_append, deal_count k n f hk hf,
        ← stratified_quota n m k f hf] at total
    exact (Nat.add_left_cancel total).symm
  next hf =>
    symm
    apply List.count_eq_zero_of_not_mem
    intro h
    obtain ⟨i, _, rfl⟩ := List.mem_map.mp h
    exact hf (Nat.mod_lt _ (by omega))

theorem assignment_order (k n m : Nat) (hk : 2 ≤ k) :
    assignments k (n % k) m = (deal k n m).mergeSort (fun a b => decide (a ≤ b)) := by
  have start := Nat.mod_lt n (by omega : 0 < k)
  have ordered : (assignments k (n % k) m).Pairwise (· ≤ ·) := by
    unfold assignments
    split
    · refine List.pairwise_append.mpr
        ⟨List.pairwise_lt_range.imp Nat.le_of_lt,
         (List.pairwise_lt_range' 1).imp Nat.le_of_lt, ?_⟩
      simp only [List.mem_range, List.mem_range'_1]
      omega
    · apply List.pairwise_flatMap.mpr
      refine ⟨fun _ _ => List.pairwise_replicate.mpr (.inr (Nat.le_refl _)), ?_⟩
      apply List.pairwise_lt_range.imp
      simp only [List.mem_replicate]
      grind
  refine List.Perm.eq_of_pairwise (fun _ _ _ _ => Nat.le_antisymm) ordered ?_
    ((assignment_perm k n m hk).trans (List.mergeSort_perm _ _).symm)
  simpa using List.pairwise_mergeSort (le := fun a b : Nat => decide (a ≤ b))
    (by simp; omega) (by simp; omega) (deal k n m)

-- Classes are visited by first appearance, with original row order
-- inside each class. No assumption that labels are dense or sorted.
def classes (n : Nat) (label : Nat → Nat) :=
  ((List.range n).map label).eraseDups.map (groupRows n label)

theorem distinct_keys (xs : List Nat) : xs.eraseDups.Nodup := by
  cases xs with
  | nil => simp
  | cons x rest =>
    rw [List.eraseDups_cons, List.nodup_cons]
    exact ⟨by simp [List.mem_eraseDups], distinct_keys _⟩
termination_by xs.length
decreasing_by
  rw [List.length_cons]
  exact Nat.lt_succ_of_le (List.length_filter_le _ _)

theorem class_partition (n : Nat) (label : Nat → Nat) :
    (classes n label).flatten.Perm (List.range n) ∧
      ∀ i < n, groupRows n label (label i) ∈ classes n label := by
  constructor
  · apply List.perm_iff_count.mpr
    intro i
    have count (keys : List Nat) (unique : keys.Nodup) :
        (keys.map (groupRows n label)).flatten.count i =
          if i < n ∧ label i ∈ keys then 1 else 0 := by
      induction keys with
      | nil => simp
      | cons c cs ih =>
        obtain ⟨fresh, rest⟩ := List.nodup_cons.mp unique
        have once : (groupRows n label c).Nodup := List.nodup_range.filter _
        rw [List.map_cons, List.flatten_cons, List.count_append, ih rest, once.count]
        simp [groupRows]
        grind
    rw [classes, count _ (distinct_keys _), List.count_range]
    by_cases inside : i < n
    · simp [inside, List.mem_eraseDups, List.mem_map_of_mem (List.mem_range.mpr inside)]
    · simp [inside]
  · intro i hi
    exact List.mem_map_of_mem (List.mem_eraseDups.mpr (List.mem_map_of_mem (List.mem_range.mpr hi)))

-- The identity and every within-class shuffle are allowed. Different
-- classes may use different permutations (e.g. successive RNG draws).
structure Shuffle where
  apply : List Nat → List Nat → List Nat
  perm : ∀ rows fs, (apply rows fs).Perm fs

-- Mt19937::shuffle visits i = length-1 down through 1, swapping with
-- a draw from 0..=i. The returned indices suffice; no distributional
-- assumption or model of generator state is needed.
def shufflePrefix (draw : (i : Nat) → Fin (i+1)) :
    (n : Nat) → (xs : Array Nat) → n ≤ xs.size → Array Nat
  | 0, xs, _ => xs
  | 1, xs, _ => xs
  | i+2, xs, h =>
    let j := draw (i+1)
    let next := xs.swap (i+1) j.val (by omega) (by omega)
    shufflePrefix draw (i+1) next (by simp [next]; omega)

theorem shuffle_perm (draw : (i : Nat) → Fin (i+1)) (n : Nat)
    (xs : Array Nat) (h : n ≤ xs.size) : (shufflePrefix draw n xs h).Perm xs := by
  induction n generalizing xs with
  | zero => exact .rfl
  | succ i ih =>
    cases i with
    | zero => exact .rfl
    | succ i =>
      rw [shufflePrefix]
      exact (ih _ _).trans (Array.swap_perm _ _)

def shuffled (draw : List Nat → (i : Nat) → Fin (i+1)) : Shuffle where
  apply rows fs := (shufflePrefix (draw rows) fs.length fs.toArray (by simp)).toList
  perm rows fs := by
    simpa using (shuffle_perm (draw rows) fs.length fs.toArray (by simp)).toList

def unshuffled : Shuffle := ⟨fun _ fs => fs, fun _ _ => .rfl⟩

variable (s : Shuffle)

-- Preserve the zip in the Rust implementation: a short assignment
-- vector would otherwise leave some rows silently set to fold zero.
def writes (k start : Nat) : List (List Nat) → List (Nat × Nat)
  | [] => []
  | rows :: rest =>
    rows.zip (s.apply rows (assignments k start rows.length)) ++
      writes k ((start + rows.length) % k) rest

private theorem sizes (k n : Nat) (rows : List Nat) (hk : 2 ≤ k) :
    (s.apply rows (assignments k (n % k) rows.length)).length = rows.length := by
  rw [(s.perm _ _).length_eq, (assignment_perm k n _ hk).length_eq]
  simp [deal]

-- The first projection visits each row of the concatenated groups
-- exactly once per occurrence. The second is the entire cyclic deal,
-- without a reset between groups.
theorem allocation (k n : Nat) (groups : List (List Nat)) (hk : 2 ≤ k) :
    let ws := writes s k (n % k) groups
    ws.map Prod.fst = groups.flatten ∧
      (ws.map Prod.snd).Perm (deal k n groups.flatten.length) := by
  induction groups generalizing n with
  | nil => simp [writes, deal]
  | cons rows rest ih =>
    obtain ⟨keys, values⟩ := ih (n + rows.length)
    have size := sizes s k n rows hk
    simp only [writes, Nat.mod_add_mod, List.map_append, List.flatten_cons, List.length_append,
      List.map_fst_zip (Nat.le_of_eq size.symm), List.map_snd_zip (Nat.le_of_eq size),
      keys, deal_append]
    exact ⟨trivial, ((s.perm _ _).trans (assignment_perm k n _ hk)).append values⟩

-- Last write wins at a row, with an initial zero as in Labels::zeros.
def write (ids : Nat → Nat) (p : Nat × Nat) (i : Nat) := if i = p.1 then p.2 else ids i
def scatter (ws : List (Nat × Nat)) := ws.foldl write (fun _ => 0)

private theorem readback (ws : List (Nat × Nat)) (unique : (ws.map Prod.fst).Nodup)
    (p : Nat × Nat) (mem : p ∈ ws) : scatter ws p.1 = p.2 := by
  have skip (rows : List (Nat × Nat)) (ids : Nat → Nat) (absent : p.1 ∉ rows.map Prod.fst) :
      rows.foldl write ids p.1 = ids p.1 := by
    induction rows generalizing ids with
    | nil => rfl
    | cons v vs ih =>
      simp only [List.map_cons, List.mem_cons, not_or] at absent
      rw [List.foldl_cons, ih _ absent.2, write, ite_eq_right absent.1]
  obtain ⟨left, right, split⟩ := List.append_of_mem mem
  rw [split, List.map_append, List.map_cons] at unique
  have after := (List.nodup_cons.mp (List.nodup_append.mp unique).2.1).1
  rw [scatter, split, List.foldl_append, List.foldl_cons, skip _ _ after]
  simp [write]

def plan (n k : Nat) (label : Nat → Nat) := writes s k 0 (classes n label)
def ids (n k : Nat) (label : Nat → Nat) := scatter (plan s n k label)

theorem stratified_writes (n k : Nat) (label : Nat → Nat) (hk : 2 ≤ k) :
    ((plan s n k label).map Prod.fst).Perm (List.range n) ∧
      ((List.range n).map (ids s n k label)).Perm (deal k 0 n) := by
  obtain ⟨keys, values⟩ := allocation s k 0 (classes n label) hk
  rw [Nat.zero_mod] at keys values
  have groups := (class_partition n label).1
  rw [groups.length_eq, List.length_range] at values
  have rows : ((plan s n k label).map Prod.fst).Perm (List.range n) := by
    rw [plan, keys]
    exact groups
  have read : ((plan s n k label).map Prod.fst).map (ids s n k label) =
      (plan s n k label).map Prod.snd := by
    rw [List.map_map, List.map_inj_left]
    exact readback _ (List.nodup_range.perm rows.symm)
  refine ⟨rows, (rows.symm.map _).trans ?_⟩
  rw [read]
  exact values

private theorem append_writes (k n : Nat) (left right : List (List Nat)) :
    writes s k (n % k) (left ++ right) =
      writes s k (n % k) left ++ writes s k ((n + left.flatten.length) % k) right := by
  induction left generalizing n with
  | nil => simp [writes]
  | cons g gs ih =>
    simp only [List.cons_append, writes, Nat.mod_add_mod, ih, List.flatten_cons,
      List.length_append, List.append_assoc, Nat.add_assoc]

-- Reading the final ID array at the positions of one class recovers
-- exactly that class's assignment vector, including the shuffle.
theorem class_allocation (n k : Nat) (label : Nat → Nat) (hk : 2 ≤ k)
    (left right : List (List Nat)) (rows : List Nat)
    (split : classes n label = left ++ rows :: right) :
    let start := left.flatten.length % k
    rows.map (ids s n k label) = s.apply rows (assignments k start rows.length) ∧
      ∀ f < k, (rows.map (ids s n k label)).count f =
        foldQuota rows.length k ((f + k - start) % k) := by
  intro start
  have selected : rows.map (ids s n k label) = s.apply rows (assignments k start rows.length) := by
    let block := rows.zip (s.apply rows (assignments k start rows.length))
    have sub : block ⊆ plan s n k label := by
      have parts := append_writes s k 0 left (rows :: right)
      rw [Nat.zero_mod, Nat.zero_add, writes] at parts
      rw [plan, split, parts]
      exact fun _ h => List.mem_append_right _ (List.mem_append_left _ h)
    have unique := List.nodup_range.perm (stratified_writes s n k label hk).1.symm
    have eq : (block.map Prod.fst).map (ids s n k label) = block.map Prod.snd := by
      rw [List.map_map, List.map_inj_left]
      exact fun p hp => readback _ unique p (sub hp)
    have size := sizes s k left.flatten.length rows hk
    unfold block start at eq
    rw [List.map_fst_zip (Nat.le_of_eq size.symm), List.map_snd_zip (Nat.le_of_eq size)] at eq
    exact eq
  refine ⟨selected, fun f hf => ?_⟩
  rw [selected, (s.perm _ _).count_eq, assignment_count _ _ _ _ (Nat.mod_lt _ (by omega)),
      ite_eq_left hf]

-- The global invariant needed by both array indexing and preallocation.
theorem assigned_ids (n k : Nat) (label : Nat → Nat) (hk : 2 ≤ k) :
    (∀ i < n, ids s n k label i < k) ∧
      ∀ f < k, ((List.range n).map (ids s n k label)).count f = foldQuota n k f := by
  have perm := (stratified_writes s n k label hk).2
  constructor
  · intro i hi
    have mem := perm.mem_iff.mp (List.mem_map_of_mem (List.mem_range.mpr hi))
    obtain ⟨j, _, eq⟩ := List.mem_map.mp mem
    rw [← eq]
    exact Nat.mod_lt _ (by omega)
  · intro f hf
    exact (perm.count_eq f).trans (deal_count k n f hk hf)

-- Discharge CrossFit's ID hypothesis directly from the generated plan.
theorem generated_holdout (n k i : Nat) (label : Nat → Nat) (hk : 2 ≤ k) (inside : i < n) :
    let fold := ids s n k label
    HeldOut (stratified n fold) k i (fold i) := by
  exact stratified_holdout n k i _ (assigned_ids s n k label hk).1 inside

private theorem quota_lt (m k f : Nat) (hk : 2 ≤ k) (hm : 2 ≤ m) :
    foldQuota m k f < m := by
  have := Nat.mul_le_mul_right (m / k) hk
  have := Nat.mod_add_div m k
  unfold foldQuota
  split <;> omega

-- Folds::visit reserves ordinary K-fold sizes *before* copying rows
-- according to their stratified IDs. Both buffers are filled exactly.
theorem fold_sizes (n k f : Nat) (label : Nat → Nat) (hk : 2 ≤ k) (fits : k ≤ n) (hf : f < k) :
    let block := stratified n (ids s n k label) f
    block.test.length = foldQuota n k f ∧ block.train.length = n - foldQuota n k f ∧
      0 < block.test.length ∧ 0 < block.train.length := by
  have capacity := (assigned_ids s n k label hk).2 f hf
  rw [List.count_eq_countP, List.countP_map] at capacity
  have total := List.length_eq_countP_add_countP (l := List.range n)
    (fun i => ids s n k label i != f)
  have lo : 0 < foldQuota n k f := Nat.add_pos_left (Nat.div_pos fits (by omega)) _
  have hi := quota_lt n k f hk (by omega)
  have equal (a : Nat) : decide (a = f) = (a == f) := Bool.eq_iff_iff.mpr (by simp)
  intro block
  have fill : block.test.length = foldQuota n k f ∧ block.train.length = n - foldQuota n k f := by
    simp [block, stratified, List.countP_eq_length_filter, Function.comp_def, bne_eq, equal]
      at capacity total ⊢
    omega
  exact ⟨fill.1, fill.2, by omega, by omega⟩

-- Precisely the extra class-frequency check in the require_two path:
-- every training set keeps at least one row of this observed class.
-- This is about row counts, not about their sample weights.
theorem class_survives (n k i : Nat) (label : Nat → Nat) (hk : 2 ≤ k) (inside : i < n) :
    2 ≤ (groupRows n label (label i)).length ↔
      ∀ f < k, ∃ j ∈ (stratified n (ids s n k label) f).train, label j = label i := by
  let rows := groupRows n label (label i)
  have mem : rows ∈ classes n label := (class_partition n label).2 i inside
  constructor
  · intro many f hf
    obtain ⟨before, after, split⟩ := List.append_of_mem mem
    have count := (class_allocation s n k label hk before after rows split).2 f hf
    have bound : (rows.map (ids s n k label)).count f < rows.length := by
      rw [count]
      exact quota_lt _ _ _ hk many
    rw [List.count_eq_length_filter, List.filter_map, List.length_map,
      List.length_filter_lt_length_iff_exists] at bound
    obtain ⟨j, hj, outside⟩ := bound
    simp [rows, groupRows] at hj
    exact ⟨j, by simpa [stratified, hj.1] using outside, hj.2⟩
  · intro kept
    obtain ⟨j, hj, same⟩ := kept _ ((assigned_ids s n k label hk).1 i inside)
    simp [stratified] at hj
    have a : i ∈ rows := by simp [rows, groupRows, inside]
    have b : j ∈ rows := by simp [rows, groupRows, hj.1, same]
    have ne : i ≠ j := by intro eq; exact hj.2 (congrArg _ eq.symm)
    change 2 ≤ rows.length
    match rows with
    | [] => simp at a
    | [_] => simp at a b; grind
    | _ :: _ :: _ => simp

private theorem renamed_keys (rename : Nat → Nat) (inj : ∀ a b, rename a = rename b ↔ a = b)
    (xs : List Nat) : (xs.map rename).eraseDups = xs.eraseDups.map rename := by
  cases xs with
  | nil => rfl
  | cons x rest =>
    have eq : (fun a => !(a == rename x)) ∘ rename = (fun a => !(a == x)) := by
      funext a
      apply Bool.eq_iff_iff.mpr
      simp [inj]
    rw [List.map_cons, List.eraseDups_cons, List.filter_map, eq, renamed_keys rename inj,
      List.eraseDups_cons, List.map_cons]
termination_by xs.length
decreasing_by exact Nat.lt_succ_of_le (List.length_filter_le _ _)

-- A relabeling can change the order of keys in the lookup map. It
-- cannot change class encounter order, the row lists or their assigned
-- folds, provided the same within-class permutations are used.
theorem relabel (n k : Nat) (label rename : Nat → Nat)
    (inj : ∀ a b, rename a = rename b ↔ a = b) :
    ids s n k (rename ∘ label) = ids s n k label := by
  have same : classes n (rename ∘ label) = classes n label := by
    rw [classes, classes, ← List.map_map, renamed_keys rename inj, List.map_map]
    apply List.map_congr_left
    intro c _
    apply List.filter_congr
    intro j _
    apply Bool.eq_iff_iff.mpr
    simp [inj]
  simp [ids, plan, same]

end Stratified
