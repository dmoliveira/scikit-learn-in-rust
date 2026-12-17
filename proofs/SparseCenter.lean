import FoldWeights

namespace SparseCenter

-- The extreme-weight path stores one vector of roots instead of masses.
-- Assume the supplied roots have their intended squares. No claim about
-- rounding sqrt or the numerical threshold for changing representations.
theorem split_root (raw gain unit r g u : Rat)
    (hr : r*r = raw) (hg : g*g = gain) (hu : u*u = unit) (nonzero : u ≠ 0) :
    let scaled := r * (g / u)
    scaled * scaled = raw / unit * gain := by
  have nz : unit ≠ 0 := by rw [← hu]; simp [Rat.mul_eq_zero, nonzero]
  have inverse : u⁻¹ * u⁻¹ = unit⁻¹ := by
    have one := Rat.mul_inv_cancel _ nonzero
    have prod : u⁻¹ * u⁻¹ * unit = 1 := by rw [← hu]; grind
    rw [← Rat.mul_div_cancel (a := u⁻¹ * u⁻¹) nz, prod, Rat.div_def, Rat.one_mul]
  simp only [Rat.div_def]
  rw [← inverse, ← hr, ← hg]
  grind

-- FRAC_1_SQRT_2 and its binary64 predecessor, as exact dyadics. There
-- is no rational h with h*h = 1/2. Instead establish which side of 1/2
-- each endpoint squares to; assume a stored root lies outside their gap.
def cutoff : Rat := 6369051672525773 / 9007199254740992
def previous : Rat := 6369051672525772 / 9007199254740992

theorem anchor_threshold (r : Rat) (root : 0 ≤ r) (grid : r ≤ previous ∨ cutoff ≤ r) :
    cutoff ≤ r ↔ 1/2 ≤ r*r := by
  have small : previous * previous < 1/2 := by decide +kernel
  have large : 1/2 ≤ cutoff * cutoff := by decide +kernel
  have pos : 0 ≤ cutoff := by decide +kernel
  constructor
  · intro le
    exact Rat.le_trans large (Rat.le_trans (Rat.mul_le_mul_of_nonneg_left le pos)
      (Rat.mul_le_mul_of_nonneg_right le root))
  · intro le
    rcases grid with low | high
    · have upper := Rat.le_trans (Rat.mul_le_mul_of_nonneg_left low root)
        (Rat.mul_le_mul_of_nonneg_right low (Rat.le_trans root low))
      grind only
    · exact high

theorem root_anchor (roots : List Rat)
    (valid : ∀ r ∈ roots, 0 ≤ r ∧ (r ≤ previous ∨ cutoff ≤ r)) :
    roots.findIdx (fun r => decide (cutoff ≤ r)) =
      FoldWeights.anchor (roots.map fun r => r*r) := by
  rw [FoldWeights.anchor, List.findIdx_map]
  induction roots with
  | nil => rfl
  | cons r roots ih =>
    obtain ⟨⟨pos, grid⟩, tail⟩ := List.forall_mem_cons.mp valid
    simp only [List.findIdx_cons, Function.comp_apply, ih tail, decide_eq_true_eq,
      anchor_threshold r pos grid]

-- Emit a half-open run up to each stored index, with n as the final
-- sentinel. All positions are local to the ordered training window.
def gaps (n start : Nat) : List Nat → List Nat
  | [] => List.range' start (n-start)
  | i :: rest => List.range' start (i-start) ++ gaps n (i+1) rest

private theorem runs (n start : Nat) (stored : List Nat) (fits : start ≤ n)
    (valid : ∀ i ∈ stored, start ≤ i ∧ i < n) (sorted : stored.Pairwise (· < ·)) :
    (stored ++ gaps n start stored).Perm (List.range' start (n-start)) := by
  induction stored generalizing start with
  | nil => simp [gaps]
  | cons i rest ih =>
    obtain ⟨⟨lo,hi⟩, tail⟩ := List.forall_mem_cons.mp valid
    obtain ⟨later, order⟩ := List.pairwise_cons.mp sorted
    specialize ih (i+1) hi (fun k h => ⟨later k h, (tail k h).2⟩) order
    let front := List.range' start (i-start)
    have split : List.range' start (n-start) = front ++ i :: List.range' (i+1) (n-(i+1)) := by
      rw [show n-start = (i-start)+(n-(i+1)+1) by omega, ← List.range'_append,
        Nat.one_mul, Nat.add_sub_of_le lo, List.range'_succ]
    have swap : (rest ++ front ++ gaps n (i+1) rest).Perm (front ++ rest ++ gaps n (i+1) rest) :=
      List.perm_append_comm.append_right _
    rw [List.append_assoc, List.append_assoc] at swap
    rw [split, List.cons_append, gaps]
    exact ((swap.trans (ih.append_left front)).cons i).trans List.perm_middle.symm

variable {n : Nat} {stored : List Nat}

theorem visit_once (within : stored.Sublist (List.range n)) :
    (stored ++ gaps n 0 stored).Perm (List.range n) := by
  have sorted := List.pairwise_lt_range.sublist within
  have valid : ∀ i ∈ stored, 0 ≤ i ∧ i < n :=
    fun i h => ⟨Nat.zero_le _, List.mem_range.mp (within.subset h)⟩
  rw [List.range_eq_range']
  exact runs n 0 _ (Nat.zero_le _) valid sorted

theorem implicit_rows (within : stored.Sublist (List.range n)) (i : Nat) :
    i ∈ gaps n 0 stored ↔ i < n ∧ i ∉ stored := by
  have perm := visit_once within
  have disjoint := (List.nodup_append.mp (perm.symm.nodup List.nodup_range)).2.2
  rw [← List.mem_range, ← perm.mem_iff, List.mem_append]
  exact ⟨fun h => ⟨.inr h, fun present => disjoint i present i h rfl⟩,
    fun h => h.1.resolve_left h.2⟩

theorem scatter_visits {V : Type} (x : Nat → IndexedTraining.Row V) (ids : List Nat) (j : Nat)
    (ordered : ∀ i ∈ ids, (x i).Pairwise (fun a b => a.1 < b.1)) :
    let indices := (IndexedTraining.scatter x ids j).map Prod.fst
    (indices ++ gaps ids.length 0 indices).Perm (List.range ids.length) :=
  visit_once (IndexedTraining.local_positions x ids j ordered)

abbrev Values := Nat → Rat
abbrev Column := List (Nat × Rat)

-- Stored values are rebased at the anchor before applying the shift.
-- Implicit zeros receive the entire origin correction and use no storage.
def visit (n : Nat) (stored : List Nat) (x r : Values) (origin shift : Rat) : Column :=
  (stored.map fun i => (i, (x i - origin) * r i - shift * r i)) ++
    (gaps n 0 stored).map (fun i => (i, -(origin + shift) * r i))

def centered (x r : Values) (mean : Rat) (i : Nat) := (x i - mean) * r i

variable {x : Values} (r : Values) (origin shift : Rat)
    (within : stored.Sublist (List.range n)) (zero : ∀ i < n, i ∉ stored → x i = 0)

include within zero

theorem centered_column :
    (visit n stored x r origin shift).Perm
      ((List.range n).map fun i => (i, centered x r (origin+shift) i)) := by
  have perm := (visit_once within).map (fun i => (i, centered x r (origin+shift) i))
  rw [List.map_append] at perm
  refine List.Perm.trans (List.Perm.of_eq ?_) perm
  unfold visit
  congr 1
  · apply List.map_congr_left
    intro i _
    unfold centered
    congr 1
    grind only
  · apply List.map_congr_left
    intro i h
    obtain ⟨bound, missing⟩ := (implicit_rows within i).mp h
    rw [centered, zero i bound missing]
    congr 1
    grind only

private theorem reduction (f : Nat × Rat → Rat) :
    ((visit n stored x r origin shift).map f).sum =
      ((List.range n).map fun i => f (i, centered x r (origin+shift) i)).sum := by
  have perm := (centered_column r origin shift within zero).map f
  rw [List.map_map] at perm
  rw [List.sum_eq_foldl, List.sum_eq_foldl]
  exact perm.foldl_eq' (by intros; grind) _

-- The shift calculation is a correlation with the root vector before
-- subtracting the shift. Mean-one weights include the masked positions.
theorem column_mean (positive : 0 < n) (mass : ((List.range n).map fun i => r i * r i).sum = n) :
    let total := ((visit n stored x r origin 0).map fun p => p.2 * r p.1).sum
    origin + total / n = ((List.range n).map fun i => x i * (r i * r i)).sum / n := by
  have add_back (rows : List Nat) :
      (rows.map (fun i => centered x r (origin+0) i * r i)).sum +
        origin * (rows.map (fun i => r i * r i)).sum =
        (rows.map (fun i => x i * (r i * r i))).sum := by
    induction rows with
    | nil => simp [Rat.zero_add]
    | cons i rows ih =>
      simp only [List.map_cons, List.sum_cons, centered] at ih ⊢
      grind
  have restore := add_back (List.range n)
  rw [mass] at restore
  dsimp only
  rw [reduction r origin 0 within zero (fun p => p.2 * r p.1), ← restore]
  have count := Rat.mul_inv_cancel _ (Rat.ne_of_gt (Rat.natCast_pos.mpr positive))
  simp only [Rat.div_def]
  grind

theorem norm_and_correlation (residual : Values) :
    let col := visit n stored x r origin shift
    let v := centered x r (origin+shift)
    (col.map fun p => p.2 * p.2).sum = ((List.range n).map fun i => v i * v i).sum ∧
      (col.map fun p => p.2 * residual p.1).sum =
        ((List.range n).map fun i => v i * residual i).sum :=
  ⟨reduction r origin shift within zero (fun p => p.2 * p.2),
    reduction r origin shift within zero (fun p => p.2 * residual p.1)⟩

def update (delta : Rat) (residual : Values) (p : Nat × Rat) (i : Nat) :=
  if p.1 = i then residual i + delta * p.2 else residual i

-- The in-place residual updates commute. Every live position gets
-- exactly one update; the coefficient change can have either sign.
theorem residual_update (residual : Values) (delta : Rat) (k : Nat) :
    (visit n stored x r origin shift).foldl (update delta) residual k =
      if k < n then residual k + delta * centered x r (origin+shift) k else residual k := by
  have commute (a b : Nat × Rat) (z : Values) :
      update delta (update delta z a) b = update delta (update delta z b) a := by
    funext i
    unfold update
    split <;> split <;> grind
  have perm := centered_column r origin shift within zero
  rw [perm.foldl_eq' (f := update delta) (fun a _ b _ => commute a b), List.foldl_map]
  let v := centered x r (origin+shift)
  have direct (ids : List Nat) (unique : ids.Nodup) (z : Values) :
      ids.foldl (fun acc i => update delta acc (i, v i)) z k =
        if k ∈ ids then z k + delta * v k else z k := by
    induction ids generalizing z with
    | nil => simp
    | cons i ids ih =>
      obtain ⟨absent, tail⟩ := List.nodup_cons.mp unique
      rw [List.foldl_cons, ih tail]
      simp only [List.mem_cons, update]
      grind
  simpa only [List.mem_range] using direct (List.range n) List.nodup_range residual

end SparseCenter
