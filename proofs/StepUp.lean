import Streaming

namespace StepUp

open Streaming

-- Integer keys preserve the ordering of defined p-values and cutoffs,
-- including ties. We need only monotonicity of the computed cutoffs,
-- not exact multiplication or division. Indices are zero-based.
theorem sorted_rank (xs : List Nat) (bound i : Nat) (ordered : xs.Pairwise (· ≤ ·)) :
    xs[i]?.any (fun v => decide (v ≤ bound)) ↔
      i < xs.countP (fun v => decide (v ≤ bound)) := by
  induction xs generalizing i with
  | nil => simp
  | cons a rest ih =>
    obtain ⟨first, tail⟩ := List.pairwise_cons.mp ordered
    by_cases pass : a ≤ bound
    · cases i with
      | zero => simp [pass]
      | succ i => simpa [List.countP_cons, pass] using ih i tail
    · have none (v : Nat) (h : v ∈ a :: rest) : ¬v ≤ bound := by
        rcases List.mem_cons.mp h with rfl | later
        · exact pass
        · exact fun hv => pass (Nat.le_trans (first v later) hv)
      have zero : (a :: rest).countP (fun v => decide (v ≤ bound)) = 0 :=
        List.countP_eq_zero.mpr (by simpa only [decide_eq_true_eq] using none)
      rw [zero]
      cases h : (a :: rest)[i]? with
      | none => simp
      | some v => simp [none v (List.mem_iff_getElem?.mpr ⟨i, h⟩)]

-- Scan downward from the final rank, returning zero on no match.
-- Passing is not monotone in the rank: an earlier test can fail even
-- when a later one passes.
def descend (pass : Nat → Bool) : Nat → Nat
  | 0 => 0
  | i + 1 => if pass i then i + 1 else descend pass i

private theorem descend_spec (pass : Nat → Bool) (n : Nat) :
    (descend pass n = 0 ∨ pass (descend pass n - 1)) ∧
      ∀ i < n, pass i → i < descend pass n := by
  induction n with
  | zero => simp [descend]
  | succ n ih =>
    rw [descend]
    split
    · rename_i hit
      exact ⟨.inr hit, fun _ hi _ => hi⟩
    · rename_i miss
      refine ⟨ih.1, fun i hi test => ih.2 i ?_ test⟩
      have ne : i ≠ n := fun eq => miss (eq ▸ test)
      omega

def exhaustive (p : List Nat) (cut : Nat → Nat) :=
  let xs := p.mergeSort (fun a b => decide (a ≤ b))
  descend (fun i => xs[i]?.any (fun v => decide (v ≤ cut (i+1)))) xs.length

def Largest (p : List Nat) (cut : Nat → Nat) (rank : Nat) : Prop :=
  rank ≤ fdrCount p cut rank ∧ ∀ r, r ≤ fdrCount p cut r → r ≤ rank

-- The descending search on a full sort is the independent specification.
-- It includes every value at a tied boundary and never ranks undefined tests.
private theorem exhaustive_largest (p : List Nat) (cut : Nat → Nat) :
    Largest p cut (exhaustive p cut) := by
  let xs := p.mergeSort (fun a b => decide (a ≤ b))
  have perm : xs.Perm p := List.mergeSort_perm _ _
  have ordered : xs.Pairwise (· ≤ ·) := by
    simpa using List.pairwise_mergeSort (le := fun i j : Nat => decide (i ≤ j))
      (by simp; omega) (by simp; omega) p
  let pass := fun i : Nat => xs[i]?.any (fun v => decide (v ≤ cut (i+1)))
  have slot (i : Nat) : pass i ↔ i + 1 ≤ fdrCount p cut (i+1) := by
    rw [fdrCount, ← perm.countP_eq]
    exact sorted_rank xs _ i ordered
  obtain ⟨selected, upper⟩ := descend_spec pass xs.length
  change Largest p cut (descend pass xs.length)
  constructor
  · rcases selected with zero | hit
    · rw [zero]; exact Nat.zero_le _
    · cases h : descend pass xs.length with
      | zero => exact Nat.zero_le _
      | succ i => rw [h] at hit; exact (slot i).mp hit
  · intro r hr
    cases r with
    | zero => exact Nat.zero_le _
    | succ i =>
      have size : i + 1 ≤ p.length := Nat.le_trans hr List.countP_le_length
      exact upper i (by rw [perm.length_eq]; exact size) ((slot i).mpr hr)

def candidates (p : List Nat) (cut : Nat → Nat) (upper : Nat) :=
  p.filter fun x => decide (x ≤ cut upper)

-- Every value needed by a passing rank survives the filter. Conversely,
-- deleting entries cannot make a losing rank pass. Sorting this smaller
-- list therefore finds the same maximum, with the ORIGINAL cutoff rule.
theorem fdr_fallback (p : List Nat) (cut : Nat → Nat) (upper : Nat)
    (grows : ∀ i j, i ≤ j → cut i ≤ cut j)
    (covers : ∀ r, r ≤ fdrCount p cut r → r ≤ upper) :
    (candidates p cut upper).length ≤ upper ∧
      Largest p cut (exhaustive (candidates p cut upper) cut) := by
  obtain ⟨passes, maximal⟩ := exhaustive_largest (candidates p cut upper) cut
  refine ⟨?_, Nat.le_trans passes List.filter_sublist.countP_le, ?_⟩
  · rw [candidates, ← List.countP_eq_length_filter]
    exact (fdr_tighten p cut upper grows covers).1
  · intro r hr
    apply maximal
    rw [fdrCount, candidates, List.countP_filter]
    refine Nat.le_trans hr (List.countP_mono_left ?_)
    intro v _ hv
    exact Bool.and_eq_true_iff.mpr ⟨hv,
      decide_eq_true (Nat.le_trans (of_decide_eq_true hv) (grows r upper (covers r hr)))⟩

-- Rust uses a budget of eight. A zero count or a fixed point terminates
-- immediately. Only a strict decrease can consume another pass.
def search (p : List Nat) (cut : Nat → Nat) : Nat → Nat → Nat
  | 0, upper => exhaustive (candidates p cut upper) cut
  | budget + 1, upper =>
    let count := fdrCount p cut upper
    if count = 0 ∨ count = upper then count else search p cut budget count

-- The final count is exactly the returned rank, even at rank zero. This
-- justifies allocating that many indices and including ties in the scan.
theorem fdr_search (p : List Nat) (cut : Nat → Nat) (budget upper : Nat)
    (grows : ∀ i j, i ≤ j → cut i ≤ cut j)
    (covers : ∀ r, r ≤ fdrCount p cut r → r ≤ upper) :
    let rank := search p cut budget upper
    rank = exhaustive p cut ∧ fdrCount p cut rank = rank ∧
      ∀ r, r ≤ fdrCount p cut r → r ≤ rank := by
  have largest : Largest p cut (search p cut budget upper) := by
    induction budget generalizing upper with
    | zero => exact (fdr_fallback p cut upper grows covers).2
    | succ budget ih =>
      have next := (fdr_tighten p cut upper grows covers).2
      simp only [search]
      split
      · rename_i stop
        refine ⟨?_, next⟩
        rcases stop with zero | fixed
        · rw [zero]; exact Nat.zero_le _
        · simp [fixed]
      · exact ih _ next
  have full := exhaustive_largest p cut
  exact ⟨Nat.le_antisymm (full.2 _ largest.1) (largest.2 _ full.1),
    Nat.le_antisymm (fdr_tighten _ _ _ grows largest.2).1 largest.1, largest.2⟩

-- Undefined p-values (none) retain their original positions. Dropping
-- them before numbering the columns would return the wrong indices.
def support (tests : List (Option Nat)) (keep : Nat → Bool) :=
  (tests.zipIdx.filter (fun entry => entry.1.any keep)).map Prod.snd

theorem ordered_support (tests : List (Option Nat)) (keep : Nat → Bool) :
    let ids := support tests keep
    ids.Pairwise (· < ·) ∧ ids.length = (tests.filterMap id).countP keep ∧
      ∀ i, i ∈ ids ↔ ∃ v, tests[i]? = some (some v) ∧ keep v := by
  dsimp only [support]
  refine ⟨?_, ?_, ?_⟩
  · have order : (tests.zipIdx.map Prod.snd).Pairwise (· < ·) := by
      rw [List.zipIdx_map_snd]
      exact List.pairwise_lt_range'
    rw [List.pairwise_map] at order ⊢
    exact order.filter _
  · rw [List.length_map, ← List.countP_eq_length_filter, List.countP_filterMap]
    calc
      _ = (tests.zipIdx.map Prod.fst).countP (fun v => v.any keep) := by
        rw [List.countP_map]; rfl
      _ = _ := by
        rw [List.zipIdx_map_fst]
        apply List.countP_congr
        intro v _
        cases v <;> simp
  · intro i
    rw [List.mem_map]
    constructor
    · rintro ⟨⟨p, j⟩, mem, rfl⟩
      obtain ⟨pos, kept⟩ := List.mem_filter.mp mem
      obtain ⟨v, eq, pass⟩ := (Option.any_eq_true keep p).mp kept
      exact ⟨v, (List.mk_mem_zipIdx_iff_getElem?.mp pos).trans (congrArg some eq), pass⟩
    · rintro ⟨v, pos, pass⟩
      exact ⟨(some v, i), List.mem_filter.mpr ⟨List.mk_mem_zipIdx_iff_getElem?.mpr pos, pass⟩, rfl⟩

-- FWE uses the smaller threshold alpha / width; FPR uses alpha. Both
-- tests are strict. At a fixed boundary the inclusive rule differs
-- exactly on equal, defined p-values, including a zero boundary.
theorem strict_cutoffs (tests : List (Option Nat)) (small large : Nat) (le : small ≤ large) :
    let narrow := support tests (fun v => decide (v < small))
    let wide := support tests (fun v => decide (v < large))
    let inclusive := support tests (fun v => decide (v ≤ large))
    (∀ i ∈ narrow, i ∈ wide) ∧
      (∀ i, i ∈ wide ∧ i ∉ narrow ↔ ∃ v, tests[i]? = some (some v) ∧ small ≤ v ∧ v < large) ∧
      (∀ i, i ∈ inclusive ∧ i ∉ wide ↔ tests[i]? = some (some large)) := by
  have atIndex (keep : Nat → Bool) (i : Nat) := (ordered_support tests keep).2.2 i
  dsimp only
  simp only [atIndex, decide_eq_true_eq]
  grind

def stepUp (tests : List (Option Nat)) (cut : Nat → Nat) :=
  let rank := search (tests.filterMap id) cut 8 tests.length
  if rank = 0 then [] else support tests (fun v => decide (v ≤ cut rank))

-- This is the complete step_up mask, including the zero-rank branch.
-- The reference sorts all defined tests once. Both algorithms use the
-- same cutoffs computed with the original family size.
theorem fdr_support (tests : List (Option Nat)) (cut : Nat → Nat)
    (grows : ∀ i j, i ≤ j → cut i ≤ cut j) :
    let best := exhaustive (tests.filterMap id) cut
    let ids := stepUp tests cut
    ids.Pairwise (· < ·) ∧ ids.length = best ∧
      ∀ i, i ∈ ids ↔ ∃ v, tests[i]? = some (some v) ∧ v ≤ cut best := by
  let p := tests.filterMap id
  have covers (r : Nat) (h : r ≤ fdrCount p cut r) : r ≤ tests.length :=
    Nat.le_trans h (Nat.le_trans List.countP_le_length (List.length_filterMap_le _ _))
  obtain ⟨same, count, _⟩ := fdr_search p cut 8 tests.length grows covers
  rw [same] at count
  intro best ids
  obtain ⟨order, size, hit⟩ := ordered_support tests (fun v => decide (v ≤ cut best))
  have length := size.trans count
  have exactMask : ids = support tests (fun v => decide (v ≤ cut best)) := by
    unfold ids stepUp
    rw [same]
    dsimp only
    split
    · rename_i empty
      exact (List.eq_nil_of_length_eq_zero (length.trans empty)).symm
    · rfl
  rw [exactMask]
  exact ⟨order, length, by simpa only [decide_eq_true_eq] using hit⟩

-- A reference implementation can threshold at the last *observed*
-- passing p-value, rather than the computed cutoff. At the winning
-- rank there is no observation strictly above that value but still
-- within the cutoff. This also rules out splitting a tie.
theorem observed_boundary (p xs : List Nat) (cut : Nat → Nat)
    (perm : xs.Perm p) (ordered : xs.Pairwise (· ≤ ·))
    (grows : ∀ i j, i ≤ j → cut i ≤ cut j) (positive : 0 < exhaustive p cut) :
    let rank := exhaustive p cut
    ∃ last, xs[rank - 1]? = some last ∧ last ≤ cut rank ∧
      ∀ x ∈ p, x ≤ cut rank ↔ x ≤ last := by
  intro rank
  have largest := exhaustive_largest p cut
  have fixed : fdrCount p cut rank = rank :=
    Nat.le_antisymm (fdr_tighten _ _ _ grows largest.2).1 largest.1
  have atIndex (i : Nat) : xs[i]?.any (fun v => decide (v ≤ cut rank)) ↔ i < rank := by
    unfold fdrCount at fixed
    rw [sorted_rank xs _ _ ordered, perm.countP_eq, fixed]
  have ok : rank - 1 < rank := Nat.sub_lt positive (by decide)
  obtain ⟨last, pos, pass⟩ := (Option.any_eq_true _ _).mp ((atIndex _).mpr ok)
  have bound := of_decide_eq_true pass
  refine ⟨last, pos, bound, fun x hx => ⟨?_, fun h => Nat.le_trans h bound⟩⟩
  intro h
  obtain ⟨i, hi, eq⟩ := List.mem_iff_getElem.mp (perm.mem_iff.mpr hx)
  have inside := (atIndex i).mp (by simp [List.getElem?_eq_getElem hi, eq, h])
  obtain ⟨hl, value⟩ := List.getElem?_eq_some_iff.mp pos
  rw [← eq, ← value]
  by_cases endAt : i = rank - 1
  · subst i; exact Nat.le_refl _
  · exact ordered.rel_getElem_of_lt hi hl (by omega)

-- With the same first threshold, every Bonferroni discovery also passes
-- step-up. Even a value exactly at that threshold suffices for rank one.
theorem first_cut_in_step_up (tests : List (Option Nat)) (cut : Nat → Nat)
    (grows : ∀ i j, i ≤ j → cut i ≤ cut j) (i v : Nat)
    (pos : tests[i]? = some (some v)) (pass : v ≤ cut 1) :
    i ∈ stepUp tests cut := by
  have mem : v ∈ tests.filterMap id :=
    List.mem_filterMap.mpr ⟨some v, List.mem_iff_getElem?.mpr ⟨i, pos⟩, rfl⟩
  have one : 1 ≤ fdrCount (tests.filterMap id) cut 1 :=
    List.countP_pos_iff.mpr ⟨v, mem, decide_eq_true pass⟩
  have lower := (exhaustive_largest (tests.filterMap id) cut).2 1 one
  exact ((fdr_support tests cut grows).2.2 i).mpr ⟨v, pos, Nat.le_trans pass (grows _ _ lower)⟩

end StepUp
