import ClassRuns

namespace FoldReplay

open CrossFit SplitSnapshots

-- All positions are filled before packing. No sentinel has to fit
-- alongside the k different validation IDs.
def bytes (k : Nat) :=
  if k ≤ 2^8 then 1 else if k ≤ 2^16 then 2 else if k ≤ 2^32 then 4 else 8

theorem smallest (k : Nat) (fits : k ≤ 2^64) :
    bytes k ∈ [1, 2, 4, 8] ∧ k ≤ 2^(8 * bytes k) ∧
      ∀ b ∈ [1, 2, 4, 8], k ≤ 2^(8 * b) → bytes k ≤ b := by
  unfold bytes
  repeat' split
  all_goals simp <;> omega

def pack (w n : Nat) (d : Nat → Nat) :=
  (List.range n).map fun i => BitVec.ofNat w (d i)

variable {w n k f : Nat} {d : Nat → Nat} {p : Nat → Fold}

def mask (saved : List (BitVec w)) (f : Nat) :=
  saved.map fun id => id.toNat != f

def pair (saved : List (BitVec w)) (f : Nat) : Fold :=
  let train := mask saved f
  ⟨positions train, positions (train.map (!·))⟩

-- The two flatnonzero calls preserve row order, even if a narrower
-- representation has wrapped some of the IDs.
private theorem select (n : Nat) (keep : Nat → Bool) :
    positions ((List.range n).map keep) = (List.range n).filter keep := by
  rw [positions, List.length_map, List.length_range]
  apply List.filter_congr
  intro i hi
  simp [List.getElem?_range (List.mem_range.mp hi)]

theorem readback (w n : Nat) (d : Nat → Nat) :
    pair (pack w n d) = stratified n (fun i => d i % 2^w) := by
  funext f
  simp only [pair, mask, pack, List.map_map, Function.comp_def,
    BitVec.toNat_ofNat, select, stratified, List.partition_eq_filter_filter]

theorem ordered (saved : List (BitVec w)) (f : Nat) :
    (pair saved f).train.Pairwise (· < ·) ∧ (pair saved f).test.Pairwise (· < ·) :=
  ⟨(mask_positions _).1, (mask_positions _).1⟩

theorem wide_enough (valid : ∀ i < n, d i < k) (room : k ≤ 2^w) :
    pair (pack w n d) = stratified n d := by
  rw [readback]
  funext f
  have same : ∀ i ∈ List.range n, d i % 2^w = d i := fun i hi =>
    Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le (valid i (List.mem_range.mp hi)) room)
  simp only [stratified, List.partition_eq_filter_filter, Fold.mk.injEq, Function.comp_def]
  exact ⟨List.filter_congr fun i hi => by rw [same i hi],
    List.filter_congr fun i hi => by rw [same i hi]⟩

-- Losing just the highest required bit removes an entire test fold.
-- This converse uses actual coverage, not a hypothetical large row ID.
theorem missing_fold (done : TargetSplits.assign n p k = some d) (short : 2^w < k) :
    (pair (pack w n d) (2^w)).test = [] ∧ (p (2^w)).test ≠ [] := by
  refine ⟨?_, (((TargetSplits.assigned ..).mp done).1.2.1 _ short).2.1⟩
  rw [readback]
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro i hit
  have h : d i % 2^w = 2^w := (show i < n ∧ d i % 2^w = 2^w by
    simpa [stratified] using hit).2
  exact Nat.ne_of_lt (Nat.mod_lt _ (Nat.two_pow_pos _)) h

private theorem increasing {a b : List Nat} (ha : a.Pairwise (· < ·))
    (hb : b.Pairwise (· < ·)) (same : ∀ i, i ∈ a ↔ i ∈ b) : a = b := by
  have perm := (List.perm_ext_iff_of_nodup (ha.imp Nat.ne_of_lt) (hb.imp Nat.ne_of_lt)).mpr same
  exact perm.eq_of_pairwise (by intros; omega) ha hb

-- An explicit complementary partition may pass every membership check
-- and still be unsafe to compress: a reversed training order is lost.
theorem lossless_iff (done : TargetSplits.assign n p k = some d) (w : Nat) :
    (∀ f < k, pair (pack w n d) f = p f) ↔
      k ≤ 2^w ∧ ∀ f < k, (p f).train.Pairwise (· < ·) ∧ (p f).test.Pairwise (· < ·) := by
  constructor
  · intro same
    refine ⟨Nat.le_of_not_gt fun short => ?_, fun f hf => by rw [← same f hf]; exact ordered ..⟩
    obtain ⟨empty, nonempty⟩ := missing_fold done short
    rw [same _ short] at empty
    exact nonempty empty
  · rintro ⟨room, sorted⟩ f hf
    have both := ordered (pack w n d) f
    have eq := wide_enough (d := d) (n := n)
      (fun _ hi => (TargetSplits.assigned_holdout done hi).bound) room
    have a : (pair (pack w n d) f).train = (p f).train := by
      apply increasing both.1 (sorted f hf).1
      intro i
      rw [eq, (TargetSplits.membership done hf i).2]
      simp [stratified]
    have b : (pair (pack w n d) f).test = (p f).test := by
      apply increasing both.2 (sorted f hf).2
      intro i
      rw [eq, (TargetSplits.membership done hf i).1]
      simp [stratified]
    change Fold.mk (pair (pack w n d) f).train (pair (pack w n d) f).test = p f
    rw [a, b]

-- Automatic classification CV uses the first-seen class runs without
-- a shuffle. The plan is shared, but each request starts at its own f.
def save (n k : Nat) (label : Nat → Nat) :=
  pack (8 * bytes k) n (ClassRuns.assignments Stratified.unshuffled n k label)

abbrev literal (n k : Nat) (label : Nat → Nat) :=
  stratified n (Stratified.ids Stratified.unshuffled n k label)

variable {label : Nat → Nat}

theorem automatic (hk : 2 ≤ k) (room : k ≤ 2^64) (n : Nat) (label : Nat → Nat) :
    pair (save n k label) = literal n k label := by
  rw [save, ClassRuns.same_ids _ hk]
  exact wide_enough (Stratified.assigned_ids _ n k label hk).1 (smallest k room).2.1

def resolve (k : Nat) (index : Int) :=
  let f := if index < 0 then index + k else index
  if 0 ≤ f ∧ f < k then some f.toNat else none

theorem index_iff (k : Nat) (index : Int) (f : Nat) :
    resolve k index = some f ↔ f < k ∧ (index = f ∨ index = (f : Int) - k) := by
  unfold resolve
  dsimp only
  split <;> split <;> simp <;> omega

-- A negative request is normalized before comparing it to unsigned
-- cells. Out-of-range requests must not wrap back into the plan.
theorem request_iff (hk : 2 ≤ k) (room : k ≤ 2^64) (n : Nat) (label : Nat → Nat)
    (index : Int) (split : Fold) :
    (resolve k index).map (pair (save n k label)) = some split ↔
      ∃ f < k, (index = f ∨ index = (f : Int) - k) ∧ literal n k label f = split := by
  rw [automatic hk room, Option.map_eq_some_iff]
  simp only [index_iff, and_assoc]

def payload (plan : Nat → Fold) (requests : List Nat) :=
  (requests.map fun f => (plan f).train.length + (plan f).test.length).sum

-- A retained byte count is not a peak memory bound. A caller can keep
-- as many of the newly materialized pairs as it wants.
theorem index_cost (n k : Nat) (label : Nat → Nat) (requests : List Nat) :
    let saved := save n k label
    saved.length * bytes k = n * bytes k ∧
      payload (pair saved) requests = requests.length * n := by
  intro saved
  have size : saved.length = n := by simp [saved, save, pack]
  have count (f : Nat) : (pair saved f).train.length + (pair saved f).test.length = n := by
    simp only [saved, save, readback, stratified, List.partition_eq_filter_filter, Function.comp_def]
    rw [← List.length_append, (List.filter_append_perm _ _).length_eq, List.length_range]
  simp only [payload, count, size, List.map_const', List.sum_replicate_nat, and_self]

end FoldReplay
