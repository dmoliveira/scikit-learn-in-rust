import Streaming

namespace ThresholdSweep
open Streaming

-- DiscreteBinaryRanking stores one pair of counts per level. We index
-- each pair by the actual label: false for negatives, true for positives.
abbrev Rows := List (Nat × Bool)
abbrev Table := Nat → Bool → Nat
def Fits (n : Nat) (rows : Rows) := ∀ r ∈ rows, r.1 < n
def Represents (n : Nat) (t : Table) (rows : Rows) :=
  Fits n rows ∧ ∀ i < n, ∀ y, t i y = levelCount rows i y

def total (t : Table) (n : Nat) (y : Bool) :=
  ((List.range n).map (fun i => t i y)).sum

def absent (rows : Rows) (level : Nat) (y : Bool) :=
  rows.countP (fun r => decide (r.1 < level) && r.2 == y)

theorem split_class (rows : Rows) (level : Nat) (y : Bool) :
    absent rows level y + admitted rows level y = admitted rows 0 y := by
  induction rows with
  | nil => rfl
  | cons r rows ih =>
    obtain ⟨i, label⟩ := r
    by_cases h : i < level <;> by_cases eq : label = y <;>
      simp [absent, admitted, h, eq, Nat.le_of_not_gt, show (level ≤ i) = ¬(i < level) by simp] at * <;>
      omega

theorem split_rows (rows : Rows) :
    admitted rows 0 false + admitted rows 0 true = rows.length := by
  induction rows with
  | nil => rfl
  | cons r rows ih =>
    obtain ⟨i, y⟩ := r
    cases y <;> simp [admitted] at * <;> omega

theorem above_all {rows n} (fits : Fits n rows) (y : Bool) : admitted rows n y = 0 := by
  apply List.countP_eq_zero.mpr
  intro r mem
  simp [Nat.not_le.mpr (fits r mem)]

theorem count_partition {rows n t} (rep : Represents n t rows) (y : Bool) :
    total t n y = admitted rows 0 y := by
  have segment (k : Nat) (within : k ≤ n) :
      total t k y + admitted rows k y = admitted rows 0 y := by
    induction k with
    | zero => simp [total]
    | succ k ih =>
      have prev := ih (by omega)
      have step := threshold_step rows k y
      simp only [total, List.range_succ, List.map_append, List.sum_append_nat,
        List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero] at prev ⊢
      rw [rep.2 k (by omega)]
      omega
  simpa [above_all rep.1] using segment n (Nat.le_refl _)

theorem total_rows {rows n t} (rep : Represents n t rows) :
    total t n false + total t n true = rows.length := by
  rw [count_partition rep, count_partition rep, split_rows]

-- A checked row total protects every increment and both subtractions,
-- including the one that admits the lowest observed tie group.
theorem checked_counts {rows n t} (rep : Represents n t rows) {limit : Nat}
    (fits : rows.length ≤ limit) {i : Nat} (inside : i < n) (y : Bool) :
    admitted rows (i + 1) y + t i y ≤ total t n y ∧ total t n y ≤ limit := by
  rw [rep.2 i inside, ← threshold_step, count_partition rep]
  have := split_class rows i y
  have bound : admitted rows 0 y ≤ rows.length := List.countP_le_length
  omega

def live (t : Table) (i : Nat) := t i false != 0 || t i true != 0
def levels (t : Table) (n : Nat) := (List.range n).reverse.filter (live t)

private theorem next_level (t : Table) (k : Nat) :
    levels t (k + 1) = if live t k then k :: levels t k else levels t k := by
  simp [levels, List.range_succ, List.filter_cons]

theorem live_iff {rows n t} (rep : Represents n t rows) {i : Nat} (inside : i < n) :
    live t i = true ↔ ∃ y, (i, y) ∈ rows := by
  have hit (y : Bool) : t i y ≠ 0 ↔ (i, y) ∈ rows := by
    rw [rep.2 i inside, ← Nat.pos_iff_ne_zero, levelCount, List.countP_pos_iff]
    simp
  simp only [live, Bool.or_eq_true, bne_iff_ne, hit]
  exact ⟨fun h => h.elim (fun p => ⟨false, p⟩) (fun p => ⟨true, p⟩),
    by rintro ⟨_ | _, p⟩; exact .inl p; exact .inr p⟩

theorem observed_levels {rows n t} (rep : Represents n t rows) (i : Nat) :
    i ∈ levels t n ↔ ∃ y, (i, y) ∈ rows := by
  simp only [levels, List.mem_filter, List.mem_reverse, List.mem_range]
  constructor
  · rintro ⟨inside, active⟩
    exact (live_iff rep inside).mp active
  · rintro ⟨y, mem⟩
    have inside := rep.1 _ mem
    exact ⟨inside, (live_iff rep inside).mpr ⟨y, mem⟩⟩

theorem high_to_low (t : Table) (n : Nat) : (levels t n).Pairwise (· > ·) :=
  List.Pairwise.filter _ (List.pairwise_reverse.mpr List.pairwise_lt_range)

structure Matrix where
  level : Nat
  tn : Nat
  fp : Nat
  fn : Nat
  tp : Nat

def recount (rows : Rows) (cut : Nat) : Matrix :=
  ⟨cut, absent rows cut false, admitted rows cut false,
    absent rows cut true, admitted rows cut true⟩

def scan (t : Table) (neg pos fp tp : Nat) : List Nat → List Matrix
  | [] => []
  | i :: rest =>
    let f := fp + t i false
    let p := tp + t i true
    ⟨i, neg - f, f, pos - p, p⟩ :: scan t neg pos f p rest

def iterator (t : Table) (n rows : Nat) :=
  let pos := total t n true
  scan t (rows - pos) pos 0 0 (levels t n)

-- At entry to the remaining k levels the counters describe scores ≥ k.
-- An empty level contributes nothing and must not produce a matrix.
theorem scan_suffix {rows n t} (rep : Represents n t rows) (k : Nat) (inside : k ≤ n) :
    scan t (admitted rows 0 false) (admitted rows 0 true)
        (admitted rows k false) (admitted rows k true) (levels t k) =
      (levels t k).map (recount rows) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have rest := ih (by omega)
    have step (y : Bool) : admitted rows (k + 1) y + t k y = admitted rows k y := by
      rw [rep.2 k (by omega), ← threshold_step]
    rw [next_level]
    split
    · have left (y : Bool) : admitted rows 0 y - admitted rows k y = absent rows k y := by
        have := split_class rows k y
        omega
      simp only [scan, step, left, List.map_cons, recount]
      exact congrArg (List.cons _) rest
    · rename_i skip
      simp [live] at skip
      have unchanged (y : Bool) : admitted rows (k + 1) y = admitted rows k y := by
        cases y
        · simpa [skip.1] using step false
        · simpa [skip.2] using step true
      rw [unchanged, unchanged]
      exact rest

-- The independent specification reads the original rows, including
-- when deciding whether a threshold should be displayed at all.
def observed (rows : Rows) (n : Nat) :=
  (List.range n).reverse.filter fun i => rows.any (fun r => r.1 == i)

theorem observed_eq {rows n t} (rep : Represents n t rows) :
    levels t n = observed rows n := by
  apply List.filter_congr
  intro i mem
  have inside := List.mem_range.mp (List.mem_reverse.mp mem)
  apply Bool.eq_iff_iff.mpr
  rw [live_iff rep inside, List.any_eq_true]
  simp

theorem iterator_recount {rows n t} (rep : Represents n t rows) :
    iterator t n rows.length = (observed rows n).map (recount rows) := by
  have neg : rows.length - admitted rows 0 true = admitted rows 0 false := by
    have := split_rows rows
    omega
  have result := scan_suffix rep n (Nat.le_refl _)
  rw [above_all rep.1, above_all rep.1] at result
  unfold iterator
  rw [← observed_eq rep]
  simp only [neg, count_partition rep]
  exact result

theorem emitted_levels {rows n t} (rep : Represents n t rows) :
    (iterator t n rows.length).map Matrix.level = levels t n := by
  rw [iterator_recount rep, ← observed_eq rep]
  simp [recount, Function.comp_def]

theorem merged_table {a b n t u} (left : Represents n t a) (right : Represents n u b) :
    Represents n (fun i y => t i y + u i y) (a ++ b) := by
  constructor
  · intro r mem
    exact (List.mem_append.mp mem).elim (left.1 r) (right.1 r)
  · intro i hi y
    dsimp only
    rw [left.2 i hi, right.2 i hi, level_count_merge]

theorem append_row {rows n t} (rep : Represents n t rows) {level} (inside : level < n)
    (label : Bool) :
    Represents n (fun i y => t i y + if level = i ∧ label = y then 1 else 0)
      (rows ++ [(level, label)]) := by
  apply merged_table rep (u := fun i y => if level = i ∧ label = y then 1 else 0)
  simp [Represents, Fits, inside, levelCount]

theorem checked_merge {a b n t u} (left : Represents n t a) (right : Represents n u b)
    {limit} (fits : a.length + b.length ≤ limit) {i} (inside : i < n) (y : Bool) :
    t i y + u i y ≤ limit := by
  rw [left.2 i inside, right.2 i inside]
  exact Nat.le_trans (Nat.add_le_add List.countP_le_length List.countP_le_length) fits

-- A serialized table has no raw rows. Expand its levels only in the
-- specification, so even a plausible but inconsistent saved total cannot
-- be used to justify a subtraction in the iterator.
def expand (t : Table) : Nat → Rows
  | 0 => []
  | k + 1 => expand t k ++ List.replicate (t k false) (k, false) ++
      List.replicate (t k true) (k, true)

theorem expanded_table (t : Table) (n : Nat) : Represents n t (expand t n) := by
  induction n with
  | zero => simp [Represents, Fits, expand]
  | succ n ih =>
    constructor
    · intro r mem
      simp only [expand, List.mem_append, List.mem_replicate] at mem
      rcases mem with (old | ⟨_, rfl⟩) | ⟨_, rfl⟩
      · exact Nat.lt_succ_of_lt (ih.1 r old)
      · exact Nat.lt_succ_self _
      · exact Nat.lt_succ_self _
    · intro i hi y
      have old : levelCount (expand t n) n y = 0 := by
        apply List.countP_eq_zero.mpr
        intro r h
        simp [Nat.ne_of_lt (ih.1 _ h)]
      rw [expand, level_count_merge, level_count_merge]
      by_cases eq : i = n
      · subst i
        rw [old]
        cases y <;> simp [levelCount, List.countP_replicate]
      · rw [← ih.2 i (by omega)]
        simp [levelCount, List.countP_replicate, Ne.symm eq]

theorem checkpoint_iff (t : Table) (n size : Nat) :
    total t n false + total t n true = size ↔
      ∃ rows, Represents n t rows ∧ rows.length = size := by
  constructor
  · intro eq
    exact ⟨expand t n, expanded_table _ _, (total_rows (expanded_table _ _)).symm.trans eq⟩
  · rintro ⟨rows, rep, rfl⟩
    exact total_rows rep

theorem restored_iterator {t n size} (accepted : total t n false + total t n true = size) :
    iterator t n size = (observed (expand t n) n).map (recount (expand t n)) := by
  rw [← accepted, total_rows (expanded_table t n)]
  exact iterator_recount (expanded_table t n)

-- Average precision gives each new positive the precision *after*
-- admitting the whole tie. The matrix version sees only successive
-- cumulative counts, not the histogram or the original labels.
def credit (previous : Nat) : List Matrix → Nat × Nat
  | [] => (0, 1)
  | m :: rest =>
    let q := credit m.tp rest
    ((m.tp - previous) * m.tp * q.2 + q.1 * (m.fp + m.tp), (m.fp + m.tp) * q.2)

def groups (t : Table) (ids : List Nat) := ids.map fun i => (t i true, t i false)

theorem scan_credit (t : Table) (neg pos fp tp : Nat) (ids : List Nat) :
    credit tp (scan t neg pos fp tp ids) = precisionMass tp (fp + tp) (groups t ids) := by
  induction ids generalizing fp tp with
  | nil => rfl
  | cons i rest ih =>
    have seen : fp + t i false + (tp + t i true) = fp + tp + t i true + t i false := by omega
    rw [scan]
    simp only [credit, ih, Nat.add_sub_cancel_left, groups, List.map_cons, precisionMass, seen]

theorem precision_recount {rows n t} (rep : Represents n t rows) :
    precisionMass 0 0 (groups t (levels t n)) =
      credit 0 ((observed rows n).map (recount rows)) := by
  rw [← iterator_recount rep]
  exact (scan_credit t _ _ 0 0 _).symm

theorem visible_total (t : Table) (n : Nat) (y : Bool) :
    ((levels t n).map (fun i => t i y)).sum = total t n y := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have add : total t (n + 1) y = total t n y + t n y := by
      simp [total, List.range_succ]
    rw [next_level, add]
    split
    · rw [List.map_cons, List.sum_cons, ih, Nat.add_comm]
    · rename_i empty
      simp [live] at empty
      rw [ih]
      cases y <;> simp [empty.1, empty.2]

private theorem nonempty_groups (t : Table) (n : Nat) :
    ∀ p ∈ groups t (levels t n), 0 < p.1 + p.2 := by
  intro p mem
  obtain ⟨i, hi, rfl⟩ := List.mem_map.mp mem
  have h := (List.mem_filter.mp hi).2
  simp [live] at h
  dsimp
  omega

-- With no positives this forces zero credit.
theorem precision_bounds {rows n t} (rep : Represents n t rows) :
    let q := credit 0 ((observed rows n).map (recount rows))
    0 < q.2 ∧ q.1 ≤ admitted rows 0 true * q.2 := by
  rw [← precision_recount rep]
  have sum : ((groups t (levels t n)).map Prod.fst).sum = admitted rows 0 true := by
    rw [groups, List.map_map, ← count_partition rep]
    exact visible_total _ _ _
  rw [← sum]
  exact precision_mass_bounds _ _ _ (Nat.le_refl _) (nonempty_groups t n)

-- The AP loop visits *all* levels. Even at the beginning, a group with
-- no positives adds its negatives to the selected count but never divides.
def accumulate (hits selected : Nat) (mass : Rat) : List (Nat × Nat) → Rat
  | [] => mass
  | (p, m) :: rest =>
    let n := selected + (m + p)
    if p = 0 then accumulate hits n mass rest
    else accumulate (hits + p) n (mass + p * (((hits + p : Nat) : Rat) / n)) rest

theorem skip_empty (t : Table) (n hits selected : Nat) (mass : Rat) :
    accumulate hits selected mass (groups t (List.range n).reverse) =
      accumulate hits selected mass (groups t (levels t n)) := by
  induction n generalizing hits selected mass with
  | zero => rfl
  | succ n ih =>
    rw [List.range_succ, List.reverse_append, next_level]
    split
    · unfold groups at ih
      simp only [List.reverse_singleton, List.singleton_append, groups, List.map_cons,
        accumulate, ih]
    · rename_i empty
      simp [live] at empty
      simpa [groups, accumulate, empty.1, empty.2] using ih hits selected mass

theorem accumulated_credit (gs : List (Nat × Nat)) (hits selected : Nat) (mass : Rat)
    (active : ∀ p ∈ gs, 0 < p.1 + p.2) :
    let q := precisionMass hits selected gs
    (accumulate hits selected mass gs - mass) * q.2 = (q.1 : Rat) := by
  induction gs generalizing hits selected mass with
  | nil => simp [accumulate, precisionMass, Rat.sub_self]
  | cons g rest ih =>
    obtain ⟨p, m⟩ := g
    have pos : 0 < p + m := active (p, m) (by simp)
    have nz := Rat.ne_of_gt (Rat.natCast_pos.mpr (show 0 < selected + p + m by omega))
    have tail := fun a => ih (hits + p) (selected + p + m) a
      (fun x hx => active x (List.mem_cons_of_mem _ hx))
    have width : selected + (m + p) = selected + p + m := by omega
    simp only [precisionMass, accumulate, width, Rat.natCast_add, Rat.natCast_mul] at tail ⊢
    split
    · subst p
      specialize tail mass
      simp only [Nat.add_zero, Rat.natCast_ofNat] at tail ⊢
      grind
    · have cancel := Rat.div_mul_cancel (a := ((hits + p : Nat) : Rat)) nz
      simp only [Rat.natCast_add] at cancel
      specialize tail (mass + p * ((hits + (p : Rat)) / (selected + (p : Rat) + m)))
      grind

-- Cross-multiply only after showing that the independent denominator
-- is positive. The final normalization uses one when there are no hits.
theorem average_precision {rows n t} (rep : Represents n t rows) :
    let q := credit 0 ((observed rows n).map (recount rows))
    let hits := admitted rows 0 true
    accumulate 0 0 0 (groups t (List.range n).reverse) / (max 1 (total t n true) : Nat) =
      (q.1 : Rat) / q.2 / (max 1 hits : Nat) := by
  have nz := Rat.ne_of_gt (Rat.natCast_pos.mpr (precision_bounds rep).1)
  have result := accumulated_credit _ 0 0 0 (nonempty_groups t n)
  rw [precision_recount rep] at result
  rw [skip_empty, count_partition rep]
  dsimp only at result ⊢
  rw [← result, Rat.mul_div_cancel nz]
  grind

end ThresholdSweep
