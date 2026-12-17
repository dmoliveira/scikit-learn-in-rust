import DeclaredKeys
import Elimination
import OrdinalStorage
import TargetEncoding

namespace CategoryPool

-- Counts use the ordinary axis. A query outside the declaration
-- contributes no hit, even if it later routes to the pooled column.
def add (keys ids : List Nat) (counts : Nat → Nat) (x i : Nat) :=
  counts i + if DeclaredKeys.lookup keys ids x = some i then 1 else 0

theorem histogram {keys ids : List Nat} (ready : DeclaredKeys.prepare keys = some ids)
    (rows : List Nat) (initial : Nat → Nat) (i x : Nat) (level : keys[i]? = some x) :
    rows.foldl (add keys ids) initial i = initial i + rows.count x := by
  induction rows generalizing initial with
  | nil => simp
  | cons v rows ih =>
    rw [List.foldl_cons, ih, add]
    simp only [DeclaredKeys.lookup_at ready, level, Option.some.injEq, List.count_cons, beq_iff_eq]
    split <;> split <;> omega

-- The learned path sorts and counts runs instead of probing the
-- vocabulary. Apply the adjacent-run argument with category as key.
theorem learned_counts {rows sorted : List Nat} (perm : rows.Perm sorted)
    (order : sorted.Pairwise (· ≤ ·)) :
    let groups := TargetEncoding.runs id sorted
    (groups.map TargetEncoding.Run.key).Pairwise (· < ·) ∧
      ∀ x ∈ rows, ∃ g ∈ groups, g.key = x ∧ g.rows.length = rows.count x := by
  refine ⟨(TargetEncoding.fold_runs id sorted order).2.1, ?_⟩
  intro x hx
  obtain ⟨left, g, right, split, key, _, run, _⟩ :=
    TargetEncoding.fold_complement id sorted order x (perm.mem_iff.mp hx)
  refine ⟨g, by simp [split], key, ?_⟩
  rw [run, perm.count_eq, List.count_eq_countP, List.countP_eq_length_filter]
  rfl

open Elimination (precedes less removed)

-- For frequency ties use the same ascending (key, original position)
-- order as recursive elimination. The minimum is the resolved integer
-- cutoff; the floating multiplication to obtain it is checked separately.
abbrev Counts := Nat → Nat
def rank (c : Counts) (n i : Nat) := (List.range n).countP (fun j => less c j i)
def eligible (c : Counts) (n low : Nat) := (List.range n).countP (fun i => decide (low ≤ c i))
def budget (c : Counts) (n low cap : Nat) := n - min (eligible c n low) (cap - 1)

variable {n i j low cap pivot : Nat} {c : Counts}

private theorem count_gap {xs : List Nat} {p q : Nat → Bool}
    (weak : ∀ x, p x → q x) (atX : i ∈ xs) (no : ¬p i) (yes : q i) :
    xs.countP p < xs.countP q := by
  have le (l : List Nat) : l.countP p ≤ l.countP q :=
    List.countP_mono_left (fun x _ => weak x)
  obtain ⟨a, b, rfl⟩ := List.mem_iff_append.mp atX
  have := le a
  have := le b
  simp [List.countP_append, no, yes]
  omega

theorem strict_rank (before : precedes c i j) (inside : i < n) :
    rank c n i < rank c n j := by
  apply count_gap _ (List.mem_range.mpr inside)
  · simp [less, precedes]
  · exact decide_eq_true before
  · simp only [less, decide_eq_true_eq, precedes] at before ⊢
    intro a h
    omega

theorem earlier_iff (hi : i < n) (hj : j < n) :
    precedes c i j ↔ rank c n i < rank c n j := by
  refine ⟨fun h => strict_rank h hi, fun lt => ?_⟩
  have ne : i ≠ j := by rintro rfl; omega
  have no : ¬precedes c j i := fun h => (Nat.not_lt_of_ge (Nat.le_of_lt lt)) (strict_rank h hj)
  unfold precedes at *
  omega

theorem eligible_bound (c : Counts) (n low : Nat) : eligible c n low ≤ n := by
  unfold eligible
  exact Nat.le_trans List.countP_le_length (by simp)

-- A count equal to the minimum belongs above the strict low-count
-- prefix. That prefix can contain every level, or none of them.
theorem minimum_rule (c : Counts) (low : Nat) (inside : i < n) :
    c i < low ↔ rank c n i < n - eligible c n low := by
  let small := fun j => decide (c j < low)
  have len := (List.filter_append_perm small (List.range n)).length_eq
  simp only [List.length_append, ← List.countP_eq_length_filter, List.length_range] at len
  have exactSize : (List.range n).countP small = n - eligible c n low := by
    have complement : (fun x => !small x) = fun i => decide (low ≤ c i) := by
      funext x
      apply Bool.eq_iff_iff.mpr
      simp [small]
    rw [complement] at len
    unfold eligible
    omega
  rw [← exactSize]
  constructor
  · intro below
    refine count_gap ?_ (List.mem_range.mpr inside) ?_ (decide_eq_true below)
    · simp only [small, less, decide_eq_true_eq, precedes]; intros; omega
    · simp [less, precedes]
  · intro lt
    apply Nat.lt_of_not_ge
    intro le
    apply Nat.not_le_of_gt lt
    apply List.countP_mono_left
    simp only [small, less, decide_eq_true_eq, precedes]
    intros; omega

-- The contract needed from select_nth_unstable_by_key. Neither half
-- has to be sorted, and the two comparison premises are non-strict:
-- the permutation and position key rule out a repeated pivot.
def Selected (c : Counts) (n k pivot : Nat) : Prop :=
  ∃ left right : List Nat, (left ++ pivot :: right).Perm (List.range n) ∧
    left.length = k ∧ (∀ i ∈ left, ¬precedes c pivot i) ∧
    ∀ j ∈ right, ¬precedes c j pivot

theorem cutoff_rank {k : Nat} (sel : Selected c n k pivot) :
    pivot < n ∧ rank c n pivot = k := by
  obtain ⟨left, right, perm, size, le, ge⟩ := sel
  have once := perm.nodup_iff.mpr List.nodup_range
  refine ⟨List.mem_range.mp (perm.mem_iff.mp (by simp)), ?_⟩
  have all : left.countP (fun i => less c i pivot) = left.length := by
    apply List.countP_eq_length.mpr
    intro i hi
    have ne := (List.nodup_append.mp once).2.2 i hi pivot (by simp)
    have h := le i hi
    apply decide_eq_true
    unfold precedes at *
    omega
  have zero : right.countP (fun i => less c i pivot) = 0 := by
    apply List.countP_eq_zero.mpr
    exact fun i hi h => ge i hi (of_decide_eq_true h)
  rw [rank, ← perm.countP_eq, List.countP_append, all, List.countP_cons, zero, size]
  simp [less, precedes]

-- A cap of n+1 models no cap. A cap of one pools everything.
-- The selector is called only when the count cutoff leaves too many
-- individual labels. In that case the pool takes one of the places.
def Ready (c : Counts) (n low cap pivot : Nat) :=
  0 < cap ∧ (cap ≤ eligible c n low → 1 < cap → Selected c n (n - (cap-1)) pivot)

-- The index is in bounds whenever a selection is requested. A sorted
-- permutation witnesses the weaker partition contract of the library.
theorem selector_exists (c : Counts) (n low : Nat) (pos : 0 < cap) :
    ∃ pivot, Ready c n low cap pivot := by
  by_cases active : cap ≤ eligible c n low ∧ 1 < cap
  · let k := n - (cap - 1)
    let xs := Elimination.order c (List.range n)
    obtain ⟨perm, order⟩ := Elimination.sorted c (List.range n) List.nodup_range
    have size : xs.length = n := perm.length_eq.trans List.length_range
    have inside : k < xs.length := by
      have := eligible_bound c n low
      unfold k; omega
    have split := List.take_append_drop k xs
    rw [List.drop_eq_getElem_cons inside] at split
    have ordered : xs.Pairwise (precedes c) := order
    rw [← split, List.pairwise_append, List.pairwise_cons] at ordered
    refine ⟨xs[k], pos, fun _ _ => ⟨xs.take k, xs.drop (k+1), by rw [split]; exact perm,
      (List.length_take.trans (Nat.min_eq_left (Nat.le_of_lt inside))), ?_, ?_⟩⟩
    · intro i hi
      have := ordered.2.2 i hi _ List.mem_cons_self
      unfold precedes at *
      omega
    · intro i hi
      have := ordered.2.1.1 i hi
      unfold precedes at *
      omega
  · exact ⟨0, pos, fun h p => False.elim (active ⟨h, p⟩)⟩

def mark (c : Counts) (n low cap pivot i : Nat) :=
  if n ≥ cap ∧ eligible c n low ≥ cap then
    if cap = 1 then true else less c i pivot
  else decide (c i < low)

-- The cap-one branch uses (usize::MAX, usize::MAX). Even if a count
-- reaches the machine limit, a position must be strictly below it.
theorem sentinel_cutoff {top : Nat} (size : n ≤ top) (inside : i < n) (bound : c i ≤ top) :
    c i < top ∨ (c i = top ∧ i < top) := by omega

theorem pool_rule (ok : Ready c n low cap pivot) (hi : i < n) :
    mark c n low cap pivot i ↔ rank c n i < budget c n low cap := by
  have bound := eligible_bound c n low
  have pos := ok.1
  unfold mark budget
  split
  · rename_i active
    rw [Nat.min_eq_right (by omega)]
    split
    · have top := (minimum_rule c (c i + 1) hi).mp (by omega)
      simp; omega
    · obtain ⟨hp, eq⟩ := cutoff_rank (ok.2 active.2 (by omega))
      rw [less, decide_eq_true_eq, earlier_iff hi hp, eq]
  · rw [decide_eq_true_eq, minimum_rule c low hi, Nat.min_eq_left (by omega)]

theorem stable_mask (ok : Ready c n low cap pivot) (hi : i < n) :
    mark c n low cap pivot i ↔ i ∈ removed c (List.range n) (budget c n low cap) := by
  rw [pool_rule ok hi, Elimination.removal_rule _ _ _ _ List.nodup_range,
    List.mem_range, and_iff_right hi]
  rfl

-- Pointwise criterion independent of the selector and the total
-- passing the minimum. Even at equal counts a later ID can survive.
theorem pooled_iff (ok : Ready c n low cap pivot) (hi : i < n) :
    mark c n low cap pivot i ↔ c i < low ∨ rank c n i < n - (cap - 1) := by
  rw [pool_rule ok hi, minimum_rule c low hi, budget]
  omega

theorem tied_boundary (ok : Ready c n low cap pivot) (earlier : i < j) (hj : j < n)
    (tie : c i = c j) (later : mark c n low cap pivot j) :
    mark c n low cap pivot i := by
  have hi := Nat.lt_trans earlier hj
  exact (pool_rule ok hi).mpr
    (Nat.lt_trans (strict_rank (Or.inr ⟨tie, earlier⟩ : precedes c i j) hi)
      ((pool_rule ok hj).mp later))

theorem stricter_rule {low' cap' pivot' : Nat} (old : Ready c n low cap pivot)
    (new : Ready c n low' cap' pivot') (raise : low ≤ low') (reduce : cap' ≤ cap)
    (hi : i < n) (pooled : mark c n low cap pivot i) : mark c n low' cap' pivot' i := by
  rw [pooled_iff old hi] at pooled
  rw [pooled_iff new hi]
  omega

def mask (c : Counts) (n low cap pivot : Nat) :=
  (List.range n).map (mark c n low cap pivot)

theorem kept_count (ok : Ready c n low cap pivot) :
    (mask c n low cap pivot).count false = min (eligible c n low) (cap-1) := by
  have size := Elimination.prune_width (Elimination.initial n) c (budget c n low cap)
    List.nodup_range (by simp [Elimination.initial, budget])
  simp only [Elimination.prune, Elimination.initial, List.length_range] at size
  have eq : (mask c n low cap pivot).count false =
      ((List.range n).filter fun i => !(removed c (List.range n) (budget c n low cap)).contains i).length := by
    rw [mask, List.count_eq_countP, List.countP_map, ← List.countP_eq_length_filter]
    apply List.countP_congr
    intro i hi
    have eq := stable_mask ok (List.mem_range.mp hi)
    simp
    exact Bool.eq_false_iff.trans (not_congr eq)
  rw [eq]
  have := eligible_bound c n low
  unfold budget at *
  omega

-- Empty ordinary axes are permitted on all-missing ordinal fields.
-- The group has one code even when there is just one pooled position.
def width (bs : List Bool) := bs.count false + if true ∈ bs then 1 else 0

private theorem full_iff (bs : List Bool) : bs.count false = bs.length ↔ true ∉ bs := by
  rw [List.count_eq_countP, List.countP_eq_length]
  constructor
  · intro all mem
    exact absurd (all true mem) (by decide)
  · intro no v hv
    cases v <;> simp_all

theorem pool_present (ok : Ready c n low cap pivot) :
    true ∈ mask c n low cap pivot ↔ eligible c n low < n ∨ cap ≤ n := by
  have h := full_iff (mask c n low cap pivot)
  rw [kept_count ok, show (mask c n low cap pivot).length = n by simp [mask]] at h
  have := eligible_bound c n low
  have := ok.1
  by_cases yes : true ∈ mask c n low cap pivot <;> simp [yes] at h ⊢ <;> omega

theorem compact_width (ok : Ready c n low cap pivot) :
    width (mask c n low cap pivot) = min n (min cap (eligible c n low + 1)) := by
  simp only [width, kept_count ok, pool_present ok]
  have := eligible_bound c n low
  have := ok.1
  split <;> omega

open Baselines (frequencyCode)

theorem selected_collision (ok : Ready c n low cap pivot) (earlier : i < j) (hj : j < n) :
    let bs := mask c n low cap pivot
    frequencyCode bs i = frequencyCode bs j ↔
      rank c n i < budget c n low cap ∧ rank c n j < budget c n low cap := by
  have hi := Nat.lt_trans earlier hj
  dsimp only
  rw [Baselines.frequency_pool_collision _ _ _ earlier (by simp [mask, hj])]
  simp [mask, hi, hj, pool_rule ok hi, pool_rule ok hj]

-- Reverse map in original vocabulary order. `retained bs k` is the
-- vector just before processing position k in Group::from_mask.
def keep (bs : List Bool) (i : Nat) := bs[i]? == some false
def retained (bs : List Bool) (k : Nat) := (List.range k).filter (keep bs)
def original (bs : List Bool) (k : Nat) := (retained bs bs.length)[k]?

variable {bs : List Bool} {k : Nat}

theorem retained_size (inside : k ≤ bs.length) :
    (retained bs k).length = (bs.take k).count false := by
  have table : (List.range k).map (fun i => bs[i]?.getD true) = bs.take k := by
    apply List.ext_getElem (by simp [Nat.min_eq_left inside])
    intro i hi _
    have h : i < bs.length := Nat.lt_of_lt_of_le (by simpa using hi) inside
    simp [List.getElem?_eq_getElem h]
  rw [retained, ← table, ← List.countP_eq_length_filter, List.count_eq_countP, List.countP_map]
  apply List.countP_congr
  intro i hi
  have h := Nat.lt_of_lt_of_le (List.mem_range.mp hi) inside
  simp [keep, List.getElem?_eq_getElem h]

private theorem last_code (bs : List Bool) :
    (retained bs bs.length).length = bs.count false := by
  simpa using retained_size (Nat.le_refl bs.length)

theorem retained_at (hit : bs[i]? = some false) :
    original bs (frequencyCode bs i) = some i := by
  have hi := (List.getElem?_eq_some_iff.mp hit).choose
  have split : List.range bs.length = List.range i ++ i :: (List.range bs.length).drop (i+1) := by
    have h := List.take_append_drop i (List.range bs.length)
    rw [List.drop_eq_getElem_cons (by simpa using hi), List.take_range, List.getElem_range,
      Nat.min_eq_left (Nat.le_of_lt hi)] at h
    exact h.symm
  rw [original, frequencyCode, ite_eq_right (by simp [hit]), ← retained_size (Nat.le_of_lt hi)]
  unfold retained
  rw [split, List.filter_append, List.getElem?_append_right (Nat.le_refl _)]
  simp [keep, hit]

theorem original_iff (bs : List Bool) (k i : Nat) :
    original bs k = some i ↔ bs[i]? = some false ∧ frequencyCode bs i = k := by
  constructor
  · intro h
    have member := List.mem_of_getElem? h
    have hit : bs[i]? = some false := beq_iff_eq.mp (List.mem_filter.mp member).2
    refine ⟨hit, ?_⟩
    have unique := List.nodup_range.sublist (List.filter_sublist (p := keep bs) (l := List.range bs.length))
    have hk := (List.getElem?_eq_some_iff.mp h).choose
    exact ((unique.getElem?_inj hk).mp (h.trans (retained_at hit).symm)).symm
  · rintro ⟨hit, rfl⟩
    exact retained_at hit

theorem member_code (hi : i < bs.length) :
    frequencyCode bs i = bs.count false ↔ bs[i]? = some true := by
  cases flag : bs[i] with
  | true => simp [frequencyCode, List.getElem?_eq_getElem hi, flag]
  | false =>
    have hit : bs[i]? = some false := by simp [List.getElem?_eq_getElem hi, flag]
    have read := retained_at hit
    have lt := (List.getElem?_eq_some_iff.mp read).choose
    rw [last_code] at lt
    simp [hit, Nat.ne_of_lt lt]

theorem code_bound (hi : i < bs.length) : frequencyCode bs i < width bs := by
  rw [width]
  by_cases hit : bs[i]? = some true
  · rw [(member_code hi).mpr hit, ite_eq_left (List.mem_of_getElem? hit)]
    omega
  · have le := (List.take_sublist i bs).count_le false
    have ne := mt (member_code hi).mp hit
    rw [frequencyCode, ite_eq_right hit] at ne ⊢
    omega

-- The width check is necessary as well as sufficient: every ordinary
-- code below it can be queried, even for a declared but absent category.
theorem code_range (bs : List Bool) (k : Nat) :
    k < width bs ↔ ∃ i < bs.length, frequencyCode bs i = k := by
  refine ⟨fun h => ?_, by rintro ⟨i, hi, rfl⟩; exact code_bound hi⟩
  by_cases lt : k < bs.count false
  · rw [← last_code] at lt
    obtain ⟨hit, eq⟩ := (original_iff bs k _).mp (List.getElem?_eq_getElem lt)
    exact ⟨_, (List.getElem?_eq_some_iff.mp hit).choose, eq⟩
  · unfold width at h
    split at h
    · rename_i yes
      obtain ⟨i, hit⟩ := List.mem_iff_getElem?.mp yes
      have hi := (List.getElem?_eq_some_iff.mp hit).choose
      exact ⟨i, hi, ((member_code hi).mpr hit).trans (by omega)⟩
    · omega

theorem grouped_storage {fits : OrdinalStorage.Code → Prop} {limit : Nat}
    (storage : OrdinalStorage.Prefix fits limit) (ok : Ready c n low cap pivot) :
    (∀ i < n, fits (some (frequencyCode (mask c n low cap pivot) i))) ↔
      min n (min cap (eligible c n low + 1)) ≤ limit + 1 := by
  rw [← compact_width ok, ← storage]
  have size : (mask c n low cap pivot).length = n := by simp [mask]
  constructor
  · intro all k hk
    obtain ⟨i, hi, rfl⟩ := (code_range _ _).mp hk
    exact all i (size ▸ hi)
  · exact fun all i hi => all _ (code_bound (size.symm ▸ hi))

-- Only the membership list is persisted. Recompute it from the
-- forward map, including its identity shortcut when there is no pool.
def report (bs : List Bool) :=
  (List.range bs.length).filter fun i => frequencyCode bs i == bs.count false

def restore (n : Nat) (positions : List Nat) := (List.range n).map positions.contains

theorem report_member (bs : List Bool) (i : Nat) : i ∈ report bs ↔ bs[i]? = some true := by
  simp only [report, List.mem_filter, List.mem_range, beq_iff_eq]
  refine ⟨fun h => (member_code h.1).mp h.2, fun hit => ?_⟩
  have hi := (List.getElem?_eq_some_iff.mp hit).choose
  exact ⟨hi, (member_code hi).mpr hit⟩

theorem restore_mask (bs : List Bool) : restore bs.length (report bs) = bs := by
  apply List.ext_getElem (by simp [restore])
  intro i _ hi
  rw [Bool.eq_iff_iff]
  simp [restore, report_member, List.getElem?_eq_getElem hi]

theorem canonical_record (n : Nat) (positions : List Nat) :
    report (restore n positions) = positions ↔
      positions.Pairwise (· < ·) ∧ ∀ i ∈ positions, i < n := by
  have order : (report (restore n positions)).Pairwise (· < ·) :=
    List.pairwise_lt_range.filter _
  have mem (i : Nat) : i ∈ report (restore n positions) ↔ i < n ∧ i ∈ positions := by
    by_cases hi : i < n
    · simp [report_member, restore, hi]
    · simp [report, restore, hi]
  constructor
  · intro eq
    exact ⟨eq ▸ order, fun i h => ((mem i).mp (eq.symm ▸ h)).1⟩
  · rintro ⟨increasing, bounds⟩
    have perm := (List.perm_ext_iff_of_nodup (order.imp Nat.ne_of_lt)
      (increasing.imp Nat.ne_of_lt)).mpr fun i =>
        (mem i).trans ⟨And.right, fun h => ⟨bounds i h, h⟩⟩
    exact perm.eq_of_pairwise (by intros; omega) order increasing

end CategoryPool
