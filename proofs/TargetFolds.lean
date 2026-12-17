import FoldBuffers
import Sampling
import TargetRefits

namespace TargetFolds

open Baselines ClassColumns CrossFit TargetSplits TargetEncoding

-- Rust slices the permutation, not the original row numbers. The
-- explicit pair uses the untouched prefix and suffix for training.
def block (n k : Nat) (rows : List Nat) (f : Nat) : Fold :=
  let a := foldStart n k f
  let b := foldQuota n k f
  ⟨rows.take a ++ rows.drop (a + b), (rows.drop a).take b⟩

variable {n k f i j : Nat} {rows : List Nat}

theorem lengths (len : rows.length = n) (hk : 2 ≤ k) (fits : k ≤ n) (hf : f < k) :
    let q := block n k rows f
    q.test.length = foldQuota n k f ∧ q.train.length = n - foldQuota n k f ∧
      q.test ≠ [] ∧ q.train ≠ [] := by
  obtain ⟨step, pos, bound, rest⟩ := FoldBuffers.block_limits n k f hk fits hf
  simp only [block, List.length_take, List.length_drop, List.length_append,
    ← List.length_pos_iff, len]
  omega

theorem complementary (perm : rows.Perm (List.range n)) (hk : 2 ≤ k) (fits : k ≤ n)
    (hf : f < k) : Complement n (block n k rows f) := by
  obtain ⟨_, _, test, train⟩ := lengths (by simpa using perm.length_eq : rows.length = n) hk fits hf
  refine ⟨train, test, List.Perm.trans ?_ perm⟩
  simp only [block, List.append_assoc, ← List.drop_drop]
  apply List.Perm.trans (List.Perm.append_left _ List.perm_append_comm)
  rw [List.take_append_drop, List.take_append_drop]

-- After visiting m folds, the sequence of destinations is exactly a
-- prefix. This catches omission or repetition even when an ID is zero.
theorem visit_prefix (n k : Nat) (rows : List Nat) (m : Nat) (hk : 2 ≤ k)
    (fits : k ≤ n) (hm : m ≤ k) :
    tests (block n k rows) m = rows.take (foldStart n k m) := by
  induction m with
  | zero => simp [tests, foldStart]
  | succ m ih =>
    have step := (FoldBuffers.block_limits n k m hk fits hm).1
    rw [← step, List.take_add, ← ih (by omega)]
    simp [tests, List.range_succ, block]

theorem partition (perm : rows.Perm (List.range n)) (hk : 2 ≤ k) (fits : k ≤ n) :
    Partition n (block n k rows) k := by
  refine ⟨by omega, fun _ hf => complementary perm hk fits hf, ?_⟩
  rw [visit_prefix n k rows k hk fits (by omega), (fold_boundaries n k (by omega)).2.1,
    List.take_of_length_le (by simpa using Nat.le_of_eq perm.length_eq)]
  exact perm

-- The nested loop writes one (row, fold) pair per validation position.
-- NumPy instead generates all the IDs by repeating each fold number.
def updates (p : Nat → Fold) (m : Nat) :=
  (List.range m).flatMap fun g => (p g).test.map fun a => (a, g)

def repeated (n k m : Nat) :=
  (List.range m).flatMap fun g => List.replicate (foldQuota n k g) g

theorem bulk_writes (len : rows.length = n) (hk : 2 ≤ k) (fits : k ≤ n)
    (m : Nat) (hm : m ≤ k) :
    let ws := updates (block n k rows) m
    ws.map Prod.fst = rows.take (foldStart n k m) ∧ ws.map Prod.snd = repeated n k m := by
  refine ⟨?_, ?_⟩
  · rw [← visit_prefix _ _ _ _ hk fits hm]
    simp [updates, tests, List.map_flatMap, Function.comp_def]
  · induction m with
    | zero => simp [updates, repeated]
    | succ m ih =>
      have last := (lengths len hk fits hm).1
      specialize ih (by omega)
      simp only [updates, repeated, List.range_succ, List.flatMap_append, List.flatMap_singleton,
        List.map_append, List.map_map, Function.comp_def, List.map_const', last] at ih ⊢
      rw [ih]

theorem repeat_scatter (len : rows.length = n) (hk : 2 ≤ k) (fits : k ≤ n) :
    let ws := updates (block n k rows) k
    (repeated n k k).length = n ∧ ws = rows.zip (repeated n k k) := by
  obtain ⟨keys, vals⟩ := bulk_writes len hk fits k (by omega)
  rw [(fold_boundaries n k (by omega)).2.1, List.take_of_length_le (Nat.le_of_eq len)] at keys
  refine ⟨?_, List.zip_of_prod keys vals⟩
  rw [← vals, List.length_map, ← List.length_map Prod.fst, keys, len]

-- A default matters only outside the visited prefix. This argument also
-- works for repeated writes: the last matching fold would win.
theorem last_write (p : Nat → Fold) (m i : Nat) (initial : Nat → Nat) :
    (updates p m).foldl Stratified.write initial i = (owner p m i).getD (initial i) := by
  have run (xs : List Nat) (g : Nat) (d : Nat → Nat) :
      (xs.map fun a => (a, g)).foldl Stratified.write d i = if i ∈ xs then g else d i := by
    induction xs generalizing d with
    | nil => simp
    | cons x xs ih =>
      simp only [List.map_cons, List.foldl_cons, ih, Stratified.write, List.mem_cons]
      grind
  induction m with
  | zero => simp [updates, owner]
  | succ m ih =>
    rw [updates, List.range_succ, List.flatMap_append, List.flatMap_singleton,
      List.foldl_append, run, ← updates, ih, owner]
    split <;> rfl

def labels (n k : Nat) (rows : List Nat) :=
  (rows.zip (repeated n k k)).foldl Stratified.write (fun _ => n)

theorem automatic (perm : rows.Perm (List.range n)) (hk : 2 ≤ k) (fits : k ≤ n) :
    assign n (block n k rows) k = some (labels n k rows) := by
  refine (assigned ..).mpr ⟨partition perm hk fits, ?_⟩
  funext i
  rw [labels, ← (repeat_scatter (by simpa using perm.length_eq : rows.length = n) hk fits).2,
    last_write, ids]

-- A user-supplied permutation method could repeat a destination. With n
-- writes, passing the native bound on every cell rules out this mistake.
theorem filled_iff (len : rows.length = n) (hk : 2 ≤ k) (fits : k ≤ n) :
    (∀ i < n, labels n k rows i < n) ↔ rows.Perm (List.range n) := by
  constructor
  · intro valid
    refine (coverage_iff ..).mp ⟨len, fun i hi => ?_⟩
    have h := valid i hi
    rw [labels, ← (repeat_scatter len hk fits).2, last_write] at h
    apply Decidable.byContradiction
    intro miss
    have skipped : i ∉ tests (block n k rows) k := by
      rw [visit_prefix n k rows k hk fits (by omega)]
      exact fun hit => miss (List.mem_of_mem_take hit)
    rw [(fold_stamp ..).1.mpr skipped, Option.getD_none] at h
    omega
  · intro perm i hi
    exact Nat.lt_of_lt_of_le (assigned_holdout (automatic perm hk fits) hi).bound fits

theorem native_labels (perm : rows.Perm (List.range n)) (hk : 2 ≤ k) (fits : k ≤ n)
    (hi : i < n) :
    Stratified.scatter (updates (block n k rows) k) i = labels n k rows i := by
  have ok := partition perm hk fits
  have hit := ok.2.2.mem_iff.mpr (List.mem_range.mpr hi)
  have seen := mt (fold_stamp (block n k rows) k i).1.mp (fun absent => absent hit)
  rw [Stratified.scatter, last_write, ((assigned ..).mp (automatic perm hk fits)).2, ids]
  cases eq : owner (block n k rows) k i with
  | none => contradiction
  | some => rfl

-- The ID belongs at the original row i, not at its shuffled position j.
theorem position (perm : rows.Perm (List.range n)) (hk : 2 ≤ k) (fits : k ≤ n)
    (hit : rows[j]? = some i) (hf : f < k) :
    labels n k rows i = f ↔ foldStart n k f ≤ j ∧ j < foldStart n k (f + 1) := by
  have hi := List.mem_range.mp (perm.subset (List.mem_of_getElem? hit))
  have step := (FoldBuffers.block_limits n k f hk fits hf).1
  have test := (membership (automatic perm hk fits) hf i).1.trans (and_iff_right hi)
  rw [← test, List.mem_iff_getElem?]
  simp only [block, List.getElem?_take, List.getElem?_drop]
  constructor
  · rintro ⟨t, atRow⟩
    split at atRow
    · have unique := perm.symm.nodup List.nodup_range
      obtain ⟨a, ha⟩ := List.getElem?_eq_some_iff.mp hit
      obtain ⟨b, hb⟩ := List.getElem?_eq_some_iff.mp atRow
      have eq := unique.idxOf_getElem _ a
      rw [ha, ← hb, unique.idxOf_getElem] at eq
      omega
    · contradiction
  · intro inside
    exact ⟨j - foldStart n k f, by rw [ite_eq_left (by omega), Nat.add_sub_of_le inside.1, hit]⟩

theorem shuffled (n k : Nat) (draw : Sampling.Draw) (hk : 2 ≤ k) (fits : k ≤ n) :
    let rows := Sampling.permuted n draw
    assign n (block n k rows) k = some (labels n k rows) :=
  automatic (Sampling.permutation_order ..) hk fits

-- A shuffle within a block is unobservable even to a rounded reduction:
-- the encoder sorts by the stored ID and the original row, not by j.
theorem same_assignment {other : List Nat} (a : rows.Perm (List.range n))
    (b : other.Perm (List.range n)) (hk : 2 ≤ k) (fits : k ≤ n) :
    labels n k rows = labels n k other ↔
      ∀ f < k, (block n k rows f).test.Perm (block n k other f).test := by
  have left := automatic a hk fits
  have right := automatic b hk fits
  have unique {xs : List Nat} {g : Nat} (perm : xs.Perm (List.range n)) (hf : g < k) :=
    List.nodup_append.mp ((complementary perm hk fits hf).2.2.symm.nodup List.nodup_range)
  constructor
  · intro eq g hg
    apply (List.perm_ext_iff_of_nodup (unique a hg).2.1 (unique b hg).2.1).mpr
    intro t
    rw [(membership left hg t).1, (membership right hg t).1, eq]
  · intro same
    have all : ∀ g < k, (block n k rows g).train.Perm (block n k other g).train := by
      intro g hg
      apply (List.perm_ext_iff_of_nodup (unique a hg).1 (unique b hg).1).mpr
      intro t
      have eq := (same g hg).mem_iff (a := t)
      rw [(membership left hg t).1, (membership right hg t).1] at eq
      rw [(membership left hg t).2, (membership right hg t).2]
      grind
    rw [reorder _ _ _ _ (fun g hg => ⟨all g hg, same g hg⟩), right] at left
    exact (Option.some.inj left).symm

variable (perm : rows.Perm (List.range n)) (hk : 2 ≤ k) (fits : k ≤ n)
  (hit : rows[j]? = some i) (hf : f < k)
  (inside : foldStart n k f ≤ j ∧ j < foldStart n k (f + 1))
include perm hk fits hit hf inside

private theorem at_position : i ∈ (block n k rows f).test :=
  (membership (automatic perm hk fits) hf i).1.mpr
    ⟨List.mem_range.mp (perm.subset (List.mem_of_getElem? hit)),
     (position perm hk fits hit hf).mpr inside⟩

theorem reduction_rows :
    let d := labels n k rows
    let train := training d i (rowOrder n d)
    train.Perm (block n k rows f).train ∧ train.length = n - foldQuota n k f := by
  have same := TargetRefits.training_rows (automatic perm hk fits) hf
    (at_position perm hk fits hit hf inside) (reduction_order n (labels n k rows)).1
  have len : rows.length = n := by simpa using perm.length_eq
  exact ⟨same, same.length_eq.trans (lengths len hk fits hf).2.1⟩

theorem block_isolation {Y S V : Type} (r : Reducer Y S) (y z : Nat → Y)
    (same : ∀ a ∈ (block n k rows f).train, y a = z a)
    (key : Nat → Nat) (known : Bool) (mean : Summary S → V) (estimate : Summary S → Summary S → V) :
    let d := labels n k rows
    ∃ value, encode r d key i (rowOrder n d) y known mean estimate = some value ∧
      encode r d key i (rowOrder n d) z known mean estimate = some value := by
  obtain ⟨allRows, sorted⟩ := reduction_order n (labels n k rows)
  exact TargetRefits.explicit_isolation r (automatic perm hk fits) hf
    (at_position perm hk fits hit hf inside) allRows sorted y z same key known mean estimate

theorem permuted_refit (key : Nat → Nat) (y : Nat → Rat) (known : Bool)
    (estimate : Summary (Rat × Rat) → Summary (Rat × Rat) → Rat) :
    let d := labels n k rows
    let train := (block n k rows f).train
    let group := train.filter fun a => key a == key i
    let prior := moments (train.map y)
    encode exactStats d key i (rowOrder n d) y known (fun s => s.data.1) estimate =
      some (if known && group.length != 0 then estimate (moments (group.map y)) prior
            else prior.data.1) := by
  obtain ⟨allRows, sorted⟩ := reduction_order n (labels n k rows)
  exact TargetRefits.explicit_refit (automatic perm hk fits) hf
    (at_position perm hk fits hit hf inside) allRows sorted key y known estimate

end TargetFolds
