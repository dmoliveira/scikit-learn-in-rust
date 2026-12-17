import TargetCounts

namespace TargetPairs

open Selection (groupRows)
open Baselines (foldQuota)
open TargetSplits TargetCells

-- Support is a property of the pair, not of two marginal histograms.
def joint (n : Nat) (y key : Nat → Nat) (c x : Nat) :=
  (groupRows n y c).filter (fun i => key i == x)

def spread (d : Nat → Nat) : List Nat → Bool
  | [] => false
  | i :: rest => rest.any (fun j => d j != d i)

variable {d key y : Nat → Nat} {i j c x f k n : Nat} {p : Nat → CrossFit.Fold}

theorem joint_row : j ∈ joint n y key c x ↔ j < n ∧ y j = c ∧ key j = x := by
  simp [joint, groupRows, and_comm]

theorem two_ids (d : Nat → Nat) (rows : List Nat) :
    spread d rows ↔ ∃ i ∈ rows, ∃ j ∈ rows, d j ≠ d i := by
  cases rows with
  | nil => simp [spread]
  | cons a rows =>
    simp only [spread, List.any_eq_true, bne_iff_ne, List.mem_cons]
    constructor
    · rintro ⟨j, hj, ne⟩
      exact ⟨a, .inl rfl, j, .inr hj, ne⟩
    · rintro ⟨i, hi, j, hj, ne⟩
      by_cases eq : d i = d a
      · exact ⟨j, hj.resolve_left (by grind), by grind⟩
      exact ⟨i, hi.resolve_left (by grind), eq⟩

theorem every_fold {rows : List Nat} (hk : 0 < k) (valid : ∀ i ∈ rows, d i < k) :
    spread d rows ↔ ∀ f < k, ∃ i ∈ rows, d i ≠ f := by
  rw [two_ids]
  constructor
  · rintro ⟨i, hi, j, hj, ne⟩ f _
    by_cases eq : d i = f
    · exact ⟨j, hj, eq ▸ ne⟩
    exact ⟨i, hi, eq⟩
  · intro all
    obtain ⟨i, hi, _⟩ := all 0 hk
    exact ⟨i, hi, all (d i) (valid i hi)⟩

theorem survives (done : assign n p k = some d) (hf : f < k) (y : Nat → Nat)
    (a : Field) (c x : Nat) :
    c ∈ (peers a (p f).train x).map y ↔ ∃ i ∈ joint n y a.key c x, d i ≠ f := by
  simp only [List.mem_map, peers, List.mem_filter, (membership done hf _).2, beq_iff_eq, joint_row]
  grind

theorem survival_iff (done : assign n p k = some d) (y : Nat → Nat) (a : Field) (c x : Nat) :
    spread d (joint n y a.key c x) ↔ ∀ f < k, c ∈ (peers a (p f).train x).map y := by
  rw [every_fold (k := k) ((assigned ..).mp done).1.1
    (fun _ h => (assigned_holdout done (joint_row.mp h).1).bound)]
  exact forall_congr' fun f => forall_congr' fun hf => (survives done hf y a c x).symm

-- An observed pair can disappear from only one training complement.
-- Its rows identify that fold even without inspecting the other pairs.
theorem only_loss (done : assign n p k = some d) (a : Field) (hi : i < n) (hf : f < k)
    (missing : y i ∉ (peers a (p f).train (a.key i)).map y) : f = d i := by
  apply Classical.byContradiction
  exact fun ne => missing ((survives done hf ..).mpr ⟨i, joint_row.mpr ⟨hi, rfl, rfl⟩, Ne.symm ne⟩)

theorem isolated_pair (done : assign n p k = some d) (a : Field) (hi : i < n) :
    y i ∈ (peers a (p (d i)).train (a.key i)).map y ↔
      spread d (joint n y a.key (y i) (a.key i)) := by
  rw [survival_iff done]
  constructor
  · intro hit f hf
    apply Classical.byContradiction
    intro miss
    rw [only_loss done a hi hf miss] at miss
    exact miss hit
  · exact fun all => all _ (assigned_holdout done hi).bound

open TargetBlock TargetBlend

-- Only a strictly positive fixed pseudocount lends support to an
-- absent pair. Adaptive smoothing sees zero local indicator variance.
def borrows (smooth : Option Rat) := ∃ s, smooth = some s ∧ 0 < s

theorem column_support {group train : Labels} (pop : group ≠ []) (sub : group ⊆ train)
    {smooth : Option Rat} (valid : ∀ s, smooth = some s → 0 ≤ s) (c : Nat) :
    0 < fitted smooth group train c ↔ c ∈ group ∨ borrows smooth ∧ c ∈ train := by
  obtain ⟨v, hv⟩ := List.exists_mem_of_ne_nil _ pop
  have rows := List.ne_nil_of_mem (sub hv)
  have g := frequency pop c
  have p := frequency rows c
  have hn := Rat.natCast_pos.mpr (List.length_pos_iff.mpr pop)
  by_cases hit : c ∈ group
  · have both := sub hit
    have gp : 0 < min (pair group train c).1 (pair group train c).2 := by
      simp only [pair]; grind
    refine iff_of_true ?_ (.inl hit)
    cases smooth with
    | none =>
      rw [adaptive_column pop rows]
      have := (adaptive_bounds (z := pair group train c) hn ⟨g.1, g.2.1⟩ ⟨p.1, p.2.1⟩).1
      grind
    | some s =>
      rw [fixed_column]
      have := (blend_bounds (pair group train c) hn (valid s rfl)).1
      grind
  have zero := g.2.2.1.mpr hit
  have lt : freq train c < 1 := by
    apply Rat.lt_of_le_of_ne p.2.1
    exact fun one => hit ((p.2.2.2.mp one v (sub hv)).symm ▸ hv)
  cases smooth with
  | none =>
    rw [adaptive_column pop rows, adaptive]
    have nz : 1 - freq train c ≠ 0 := by grind
    simp [pair, variance, Rat.mul_eq_zero, nz, zero, hit, borrows, blend, Rat.div_def]
    split <;> grind
  | some s =>
    rw [fixed_column]
    have := valid s rfl
    simp only [pair, zero, hit, false_or, borrows, Option.some.injEq, exists_eq_left']
    refine ⟨fun pos => ?_, fun h => prior_only _ hn h.1 (by grind)⟩
    have nz : s * freq train c ≠ 0 := by
      intro h
      rw [blend] at pos
      simp only [Rat.zero_mul, Rat.zero_add, Rat.mul_comm (freq train c), h, Rat.div_def] at pos
      grind
    simp only [ne_eq, Rat.mul_eq_zero] at nz
    grind

theorem refit_support {m : Plan} (a : Field) {train : List Nat} (rows : train ≠ [])
    (valid : ∀ s, m.smooth = some s → 0 ≤ s) (x c : Nat) :
    0 < refit m a train x c ↔
      c ∈ (peers a train x).map m.y ∨
      (x ∉ a.keys ∨ peers a train x = [] ∨ borrows m.smooth) ∧ c ∈ train.map m.y := by
  have sub : (peers a train x).map m.y ⊆ train.map m.y :=
    (List.filter_sublist.map m.y).subset
  simp only [refit]
  split
  · next h =>
    rw [column_support (by simp [h.2]) sub valid]
    simp [h.1, h.2]
  · next miss =>
    have := frequency (ys := train.map m.y) (by simp [rows]) c
    by_cases h : c ∈ (peers a train x).map m.y
    · have := sub h
      grind
    grind

-- A returned zero for this row's own class diagnoses concentration in
-- one fold only when the key is known, survives, and has no fixed loan.
theorem own_class {m : Plan} {a : Field} (done : assign m.n p k = some m.fold)
    (ok : TargetCells.Valid m a) (hi : i < m.n)
    (known : a.key i ∈ a.keys) (pop : peers a (p (m.fold i)).train (a.key i) ≠ [])
    (valid : ∀ s, m.smooth = some s → 0 ≤ s) (mode : ¬ borrows m.smooth) :
    0 < TargetCounts.read m a i (m.y i) ↔
      spread m.fold (joint m.n m.y a.key (m.y i) (a.key i)) := by
  have held := assigned_holdout done hi
  rw [TargetCounts.held_count done held.bound ((membership done held.bound i).1.mpr ⟨hi,rfl⟩) ok,
    refit_support a (((assigned ..).mp done).1.2.1 _ held.bound).1 valid, isolated_pair done a hi]
  simp [known, pop, mode]

-- Stratification balances the class as a whole. Its largest validation
-- quota is ceil(m/k), attained by the first fold in the cyclic deal.
def capacity (m k : Nat) := foldQuota m k 0

theorem quota_limit (s : Stratified.Shuffle) (hk : 2 ≤ k) (hi : i < n)
    (y : Nat → Nat) (hf : f < k) :
    let rows := groupRows n y (y i)
    (rows.map (Stratified.ids s n k y)).count f ≤ capacity rows.length k := by
  intro rows
  obtain ⟨left, right, split⟩ := List.append_of_mem ((Stratified.class_partition n y).2 i hi)
  rw [(Stratified.class_allocation s n k y hk left right rows split).2 f hf]
  unfold capacity foldQuota
  split <;> split <;> omega

theorem guaranteed (s : Stratified.Shuffle) (hk : 2 ≤ k) (hi : i < n)
    (many : capacity (groupRows n y (y i)).length k < (joint n y key (y i) x).length) :
    spread (Stratified.ids s n k y) (joint n y key (y i) x) := by
  let ids := Stratified.ids s n k y
  let rows := joint n y key (y i) x
  apply (every_fold (k := k) (by omega) (fun _ h =>
    (Stratified.assigned_ids s n k y hk).1 _ (joint_row.mp h).1)).mpr
  intro f hf
  have sub : rows.Sublist (groupRows n y (y i)) := List.filter_sublist
  have less : (rows.map ids).count f < rows.length :=
    Nat.lt_of_le_of_lt (Nat.le_trans ((sub.map ids).count_le f) (quota_limit s hk hi y hf)) many
  rw [List.count_eq_length_filter, List.filter_map, List.length_map,
    List.length_filter_lt_length_iff_exists] at less
  simpa [Function.comp_def] using less

-- Conversely reserve copies of the peak fold for matching rows.
-- A different ID, if available, always goes to a nonmatching row.
-- This witnesses an allowed permutation, not the output of a chosen seed.
def arrange (want : Nat → Bool) (f : Nat) : List Nat → List Nat → List Nat
  | [], _ => []
  | i :: rest, fs =>
    let pick := if want i then f else (fs.find? (· != f)).getD f
    pick :: arrange want f rest (fs.erase pick)

theorem reserve {rows fs : List Nat} {want : Nat → Bool}
    (size : rows.length = fs.length) (fits : (rows.filter want).length ≤ fs.count f) :
    (arrange want f rows fs).Perm fs ∧
    ∀ d : Nat → Nat, rows.map d = arrange want f rows fs → ∀ i ∈ rows, want i → d i = f := by
  induction rows generalizing fs with
  | nil =>
    have : fs = [] := List.length_eq_zero_iff.mp size.symm
    simp [arrange, this]
  | cons i rest ih =>
    let pick := if want i then f else (fs.find? (· != f)).getD f
    have chosen : pick ∈ fs ∧ (rest.filter want).length ≤ (fs.erase pick).count f := by
      rw [List.filter_cons] at fits
      by_cases hit : want i
      · simp only [pick, hit, ite_true, List.length_cons, List.count_erase_self] at fits ⊢
        exact ⟨List.count_pos_iff.mp (by omega), by omega⟩
      · cases found : fs.find? (· != f) with
        | some g =>
          have chosen := List.find?_some found
          have diff : f ≠ g := Ne.symm (bne_iff_ne.mp chosen)
          simp only [pick, ite_eq_right hit, found, Option.getD_some, List.count_erase_of_ne diff]
          exact ⟨List.mem_of_find?_eq_some found, by simpa [hit] using fits⟩
        | none =>
          have full : fs.count f = fs.length := List.count_eq_length.mpr fun g hg => by
            have := List.find?_eq_none.mp found g hg
            simp at this
            exact this.symm
          have := List.length_filter_le want rest
          rw [List.length_cons] at size
          simp only [pick, ite_eq_right hit, found, Option.getD_none, List.count_erase_self]
          exact ⟨List.count_pos_iff.mp (by omega), by omega⟩
    have len : rest.length = (fs.erase pick).length := by
      rw [List.length_erase_of_mem chosen.1, ← size, List.length_cons]; omega
    obtain ⟨perm, placed⟩ := ih len chosen.2
    refine ⟨(perm.cons pick).trans (List.perm_cons_erase chosen.1).symm, ?_⟩
    intro d eq
    obtain ⟨head, tail⟩ := List.cons.inj eq
    exact List.forall_mem_cons.mpr ⟨by intro hit; simpa [hit] using head, placed d tail⟩

def concentrate (want : Nat → Bool) (f : Nat) : Stratified.Shuffle where
  apply rows fs :=
    if rows.length = fs.length ∧ (rows.filter want).length ≤ fs.count f then
      arrange want f rows fs
    else fs
  perm rows fs := by
    split
    · next h => exact (reserve h.1 h.2).1
    · exact .rfl

theorem can_lose (hk : 2 ≤ k) (hi : i < n)
    (fits : (joint n y key (y i) x).length ≤ capacity (groupRows n y (y i)).length k) :
    ∃ s : Stratified.Shuffle, ∃ f < k,
      ∀ j ∈ joint n y key (y i) x, Stratified.ids s n k y j = f := by
  let rows := groupRows n y (y i)
  obtain ⟨left, right, split⟩ := List.append_of_mem ((Stratified.class_partition n y).2 i hi)
  let f := left.flatten.length % k
  let fs := Stratified.assignments k f rows.length
  let want := fun j => key j == x
  let s := concentrate want f
  have hf : f < k := Nat.mod_lt _ (by omega)
  have size : rows.length = fs.length := by
    unfold fs f
    rw [(Stratified.assignment_perm k left.flatten.length rows.length hk).length_eq]
    simp [Stratified.deal]
  have cap : fs.count f = capacity rows.length k := by
    simp [fs, Stratified.assignment_count _ _ _ _ hf, hf, capacity]
  have enough : (rows.filter want).length ≤ fs.count f := cap.symm ▸ fits
  have order : rows.map (Stratified.ids s n k y) = arrange want f rows fs := by
    have eq := (Stratified.class_allocation s n k y hk left right rows split).1
    change rows.map _ = s.apply rows fs at eq
    simpa only [s, concentrate, ite_eq_left (And.intro size enough)] using eq
  refine ⟨s, f, hf, fun j hj => ?_⟩
  exact (reserve size enough).2 _ order j (List.mem_filter.mp hj).1 (List.mem_filter.mp hj).2

theorem robust_iff (hk : 2 ≤ k) (hi : i < n) (y key : Nat → Nat) (x : Nat) :
    (∀ s : Stratified.Shuffle, spread (Stratified.ids s n k y) (joint n y key (y i) x)) ↔
      capacity (groupRows n y (y i)).length k < (joint n y key (y i) x).length := by
  refine ⟨fun all => ?_, fun many s => guaranteed s hk hi many⟩
  apply Nat.lt_of_not_ge
  intro small
  obtain ⟨s, f, _, only⟩ := can_lose hk hi small
  obtain ⟨a, ha, b, hb, ne⟩ := (two_ids ..).mp (all s)
  exact ne ((only b hb).trans (only a ha).symm)

end TargetPairs
