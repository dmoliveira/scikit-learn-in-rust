import LabelIdentity

namespace ThresholdCurves

open LabelIdentity

-- Fixed class identities across folds. The positive key can be the smaller
-- one; true means it owns the second column of this particular fit.
def column (neg pos : Nat) (fitted : List Nat) : Option Bool :=
  if fitted = [neg, pos] then some true
  else if fitted = [pos, neg] then some false
  else none

variable {neg pos : Nat} {fitted : List Nat} {second : Bool}

theorem checked_order (different : neg ≠ pos) :
    column neg pos fitted = some second ↔
      fitted = if second then [neg, pos] else [pos, neg] := by
  cases second <;> simp [column] <;> split <;> simp_all

theorem probability_column (different : neg ≠ pos) (found : column neg pos fitted = some second)
    {A : Type} (p : Nat → A) :
    (fitted.map p)[second.toNat]? = some (p pos) := by
  rw [(checked_order different).mp found]
  cases second <;> rfl

-- A signed margin is reported for the local second key. In contrast, a
-- probability is selected directly without a complement or any rounding.
theorem margin_sign (different : neg ≠ pos) (found : column neg pos fitted = some second)
    (m : Nat → Int) (opposite : m neg = -m pos) :
    fitted[1]?.map (fun key => if second then m key else -m key) = some (m pos) := by
  rw [(checked_order different).mp found]
  cases second <;> simp [opposite]

theorem oriented_labels (different : neg ≠ pos) (found : column neg pos fitted = some second)
    (scores : List Int) (cut : Int) :
    scores.map (fun s => fitted[if cut ≤ s then second.toNat else 1 - second.toNat]?) =
      (classify neg pos scores cut).map some := by
  rw [(checked_order different).mp found, classify, List.map_map, List.map_inj_left]
  intro s _
  cases second <;> by_cases pass : cut ≤ s <;> simp [pass]

-- After orientation, natural ranks preserve the joint order and ties of
-- responses and cutoffs. The lower bound searches a sorted copy, not the
-- original row order. Any number of entries may equal the query.
def probe (xs : List Nat) (cut : Nat) :=
  let sorted := xs.mergeSort (· ≤ ·)
  lower sorted cut 0 sorted.length

private theorem prefix_size (xs : List Nat) (cut : Nat) (order : xs.Pairwise (· ≤ ·)) :
    ClassColumns.slot xs cut = xs.countP (· < cut) := by
  induction xs with
  | nil => rfl
  | cons s rest ih =>
    obtain ⟨first, tail⟩ := List.pairwise_cons.mp order
    by_cases lt : s < cut
    · simpa [ClassColumns.slot, lt] using ih tail
    · have none : rest.countP (· < cut) = 0 := by
        apply List.countP_eq_zero.mpr
        exact fun x hx le => lt (Nat.lt_of_le_of_lt (first _ hx) (of_decide_eq_true le))
      simp [ClassColumns.slot, lt, none]

theorem negative_prefix (xs : List Nat) (cut : Nat) :
    probe xs cut = xs.countP (· < cut) := by
  have sorted : (xs.mergeSort (· ≤ ·)).Pairwise (· ≤ ·) := by
    simpa using List.pairwise_mergeSort (le := fun a b : Nat => decide (a ≤ b))
      (by simp; omega) (by simp; omega) xs
  rw [probe, search_window sorted cut 0 _ (Nat.zero_le _) (List.takeWhile_prefix _).length_le
    (Nat.le_refl _), prefix_size _ cut sorted]
  exact (List.mergeSort_perm xs _).countP_eq _

theorem positive_tail (xs : List Nat) (cut : Nat) :
    xs.length - probe xs cut = xs.countP (cut ≤ ·) := by
  rw [negative_prefix]
  have both : xs.countP (· < cut) + xs.countP (cut ≤ ·) = xs.length := by
    induction xs with
    | nil => rfl
    | cons x xs ih =>
      simp only [List.countP_cons, List.length_cons, decide_eq_true_eq]
      split <;> split <;> omega
  omega

-- The position alone determines the entire decision vector for a fixed
-- set of rows, not just its number of positives.
theorem unoccupied_interval (xs : List Nat) (a b : Nat) (le : a ≤ b) :
    probe xs a = probe xs b ↔ ∀ x ∈ xs, x < a ∨ b ≤ x := by
  rw [negative_prefix, negative_prefix]
  induction xs with
  | nil => simp
  | cons x xs ih =>
    have mono : xs.countP (· < a) ≤ xs.countP (· < b) := List.countP_mono_left (by simp; omega)
    simp only [List.countP_cons, decide_eq_true_eq, List.forall_mem_cons, ← ih]
    split <;> split <;> omega

abbrev Fold := List (Bool × Nat)
def group (rows : Fold) (y : Bool) := (rows.filter (·.1 == y)).map Prod.snd
def truth (rows : Fold) := rows.map (·.1.toNat)
def decisions (rows : Fold) (cut : Nat) :=
  rows.map fun r => if cut ≤ r.2 then 1 else 0

theorem supported_rows (rows : Fold) (y : Bool) :
    (truth rows).count y.toNat = (group rows y).length := by
  rw [truth, List.count_eq_countP, List.countP_map, group, List.length_map,
    ← List.countP_eq_length_filter]
  apply List.countP_congr
  rintro ⟨b, s⟩ _
  cases b <;> cases y <;> simp

theorem true_negatives (rows : Fold) (cut : Nat) :
    correct (truth rows) (decisions rows cut) 0 = probe (group rows false) cut := by
  rw [negative_prefix, group, List.countP_map, List.countP_filter, correct, truth, decisions,
    List.zip_map', List.countP_map]
  apply List.countP_congr
  rintro ⟨b, s⟩ _
  cases b <;> by_cases h : cut ≤ s <;> simp [h] <;> omega

theorem true_positives (rows : Fold) (cut : Nat) :
    correct (truth rows) (decisions rows cut) 1 =
      (group rows true).length - probe (group rows true) cut := by
  rw [positive_tail, group, List.countP_map, List.countP_filter, correct, truth, decisions,
    List.zip_map', List.countP_map]
  apply List.countP_congr
  rintro ⟨b, s⟩ _
  cases b <;> by_cases h : cut ≤ s <;> simp [h]

theorem predicted_positives (rows : Fold) (cut : Nat) :
    (decisions rows cut).count 1 =
      ((group rows true).length - probe (group rows true) cut) +
      ((group rows false).length - probe (group rows false) cut) := by
  rw [positive_tail, positive_tail]
  induction rows with
  | nil => rfl
  | cons r rows ih =>
    obtain ⟨b, s⟩ := r
    cases b <;> by_cases h : cut ≤ s <;>
      simp [decisions, group, h] at ih ⊢ <;> omega

private theorem binary_hits (rows : Fold) (cut : Nat) :
    hits (truth rows) (decisions rows cut) =
      correct (truth rows) (decisions rows cut) 0 + correct (truth rows) (decisions rows cut) 1 := by
  induction rows with
  | nil => rfl
  | cons r rows ih =>
    obtain ⟨b, s⟩ := r
    cases b <;> by_cases h : cut ≤ s <;>
      simp [hits, correct, truth, decisions, h] at ih ⊢ <;> omega

-- Both binary searches are shared by all three built-in metrics. Filter
-- empty actual classes for balanced accuracy and floor F1's divisor at one.
def table (rows : Fold) (cut : Nat) : Counts :=
  let neg := group rows false
  let pos := group rows true
  let tn := probe neg cut
  let tp := pos.length - probe pos cut
  ((tn + tp, rows.length), [(tn, neg.length), (tp, pos.length)].filter (0 < ·.2),
    (2 * tp, max 1 (pos.length + (tp + (neg.length - tn)))))

def direct (rows : Fold) (cut : Nat) :=
  counts [0, 1] (truth rows) (decisions rows cut) 1

theorem curve_counts (rows : Fold) (cut : Nat) : table rows cut = direct rows cut := by
  have total : (truth rows).length = rows.length := List.length_map _
  have neg : (truth rows).count 0 = (group rows false).length := supported_rows rows false
  have pos : (truth rows).count 1 = (group rows true).length := supported_rows rows true
  simp only [direct, counts, recalls, f1Counts, List.map_cons, List.map_nil, binary_hits, total,
    predicted_positives, true_negatives, true_positives, neg, pos, table]

-- With a shared explicit grid, a fixed aggregation of the fold counts
-- includes equal-fold averaging and either direction of comparison. The
-- ranks refer to the computed scores, not to ideal real-valued means.
theorem curve_winner (folds : List Fold) (grid : Nat → Nat) (rank : List Counts → Int)
    (k : Nat) (nonempty : 0 < k) :
    let fast := fun i => rank (folds.map (table · (grid i)))
    let slow := fun i => rank (folds.map (direct · (grid i)))
    let j := Selection.bestIndex fast k
    j < k ∧ ∀ i < k, slow i ≤ slow j ∧ (slow i = slow j → j ≤ i) := by
  simp only [curve_counts]
  exact Selection.best_index _ k nonempty

def address (rows : Fold) (cut : Nat) :=
  (probe (group rows false) cut, probe (group rows true) cut)

private theorem group_gap (rows : Fold) (y : Bool) {a b : Nat} (le : a ≤ b) :
    probe (group rows y) a = probe (group rows y) b ↔
      ∀ s, (y, s) ∈ rows → s < a ∨ b ≤ s := by
  simp [unoccupied_interval _ _ _ le, group]

private theorem ordered_bins (rows : Fold) {a b : Nat} (le : a ≤ b) :
    address rows a = address rows b ↔ decisions rows a = decisions rows b := by
  rw [address, address, Prod.mk.injEq, group_gap rows false le, group_gap rows true le,
    decisions, decisions, List.map_inj_left]
  constructor
  · rintro ⟨n, p⟩ ⟨y, s⟩ row
    have empty : s < a ∨ b ≤ s := by
      cases y
      · exact n _ row
      · exact p _ row
    dsimp only
    split <;> split <;> omega
  · intro same
    have gap (y : Bool) (s : Nat) (row : (y, s) ∈ rows) : s < a ∨ b ≤ s := by
      have eq := same _ row
      dsimp only at eq
      split at eq <;> split at eq <;> omega
    exact ⟨gap false, gap true⟩

theorem same_bins (rows : Fold) (a b : Nat) :
    address rows a = address rows b ↔ decisions rows a = decisions rows b := by
  rcases Nat.le_total a b with le | le
  · exact ordered_bins rows le
  · exact eq_comm.trans ((ordered_bins rows le).trans eq_comm)

abbrev Code := List (Nat × Nat)
def signature (folds : List Fold) (cut : Nat) : Code := folds.map (address · cut)

theorem same_decisions (folds : List Fold) (a b : Nat) :
    signature folds a = signature folds b ↔
      folds.map (decisions · a) = folds.map (decisions · b) := by
  simp only [signature, List.map_inj_left, same_bins]

-- Coalescing is a specification for fixed prediction-based scores. The
-- result table still has a cell for every supplied position. Arbitrary
-- stateful scorers must be called even on repeated decisions.
def retained (code : Nat → Code) (k : Nat) :=
  (List.range k).filter fun i => (List.range i).all fun j => code j != code i

theorem retained_index (code : Nat → Code) (k i : Nat) :
    i ∈ retained code k ↔ i < k ∧ ∀ j < i, code j ≠ code i := by
  simp [retained, List.all_eq_true]

theorem representative (code : Nat → Code) (k i : Nat) (inside : i < k) :
    ∃ j ∈ retained code k, j ≤ i ∧ code j = code i := by
  let all := (List.range k).map code
  have member : code i ∈ all := List.mem_map_of_mem (List.mem_range.mpr inside)
  cases found : all.idxOf? (code i) with
  | none => exact (List.idxOf?_eq_none_iff.mp found member).elim
  | some j =>
    obtain ⟨hj, atKey, first⟩ := List.idxOf?_eq_some_iff.mp found
    simp only [all, List.length_map, List.length_range, List.getElem_map, List.getElem_range]
      at hj atKey first
    refine ⟨j, (retained_index code k j).mpr ⟨hj, ?_⟩, ?_, atKey⟩
    · exact fun x hx => atKey.symm ▸ first x hx
    · exact Nat.le_of_not_gt (fun lt => first i lt rfl)

theorem distinct_codes (code : Nat → Code) (k : Nat) :
    ((retained code k).map code).Nodup := by
  rw [List.nodup_iff_pairwise_ne, List.pairwise_map]
  have sorted : (retained code k).Pairwise (· < ·) :=
    List.pairwise_lt_range.sublist List.filter_sublist
  exact sorted.imp_of_mem (fun _ hy lt => ((retained_index _ _ _).mp hy).2 _ lt)

theorem compressed_scan (code : Nat → Code) (score : Nat → Int) (k : Nat)
    (nonempty : 0 < k) (fixed : ∀ i < k, ∀ j < k, code i = code j → score i = score j) :
    ∃ first rest, retained code k = first :: rest ∧
      Selection.winner score first rest = Selection.bestIndex score k := by
  let best := Selection.bestIndex score k
  obtain ⟨valid, highest⟩ := Selection.best_index score k nonempty
  have survives : best ∈ retained code k := by
    refine (retained_index _ _ _).mpr ⟨valid, ?_⟩
    intro i earlier eq
    have hi := Nat.lt_trans earlier valid
    exact (Nat.not_le.mpr earlier) ((highest i hi).2 (fixed i hi best valid eq))
  have sub : (retained code k).Sublist (List.range k) := List.filter_sublist
  cases order : retained code k with
  | nil => simp [order] at survives
  | cons first rest =>
    rw [order] at survives sub
    obtain ⟨chosen, wins⟩ := Selection.ordered_max score first rest (List.pairwise_lt_range.sublist sub)
    obtain ⟨a, left⟩ := highest _ (List.mem_range.mp (sub.subset chosen))
    obtain ⟨b, right⟩ := wins best survives
    exact ⟨first, rest, rfl, Nat.le_antisymm (right (Int.le_antisymm b a))
      (left (Int.le_antisymm a b))⟩

theorem coalesced_winner (folds : List Fold) (grid : Nat → Nat) (rank : List (List Nat) → Int)
    (k : Nat) (nonempty : 0 < k) :
    let code := fun i => signature folds (grid i)
    let score := fun i => rank (folds.map (decisions · (grid i)))
    ∃ first rest, retained code k = first :: rest ∧
      Selection.winner score first rest = Selection.bestIndex score k := by
  intro code score
  apply compressed_scan code score k nonempty
  intro i _ j _ same
  exact congrArg rank ((same_decisions folds (grid i) (grid j)).mp same)

end ThresholdCurves
