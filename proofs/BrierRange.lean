import TargetEncoding

namespace BrierRange

-- Work in exact probability units. A movement is the distance from
-- the least expensive endpoint for this label: p - lo for label 0,
-- hi - p for label 1. Both kinds lie between zero and the bin width.
def Inside (w : Rat) (xs : List Rat) := ∀ x ∈ xs, 0 ≤ x ∧ x ≤ w
def interior (w : Rat) (xs : List Rat) :=
  xs.countP fun x => decide (x ≠ 0 ∧ x ≠ w)
def squares (xs : List Rat) := (xs.map fun x => x*x).sum
def residue (w s : Rat) := s - ((s/w).floor : Rat)*w
def peak (w s : Rat) :=
  let r := residue w s
  (s-r)*w + r*r

variable {w s x y b : Rat} {xs : List Rat}

theorem capacity (valid : Inside w xs) : 0 ≤ xs.sum ∧ xs.sum ≤ xs.length*w := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    obtain ⟨a, rest⟩ := List.forall_mem_cons.mp valid
    have := ih rest
    rw [List.sum_cons, List.length_cons, Rat.natCast_add]
    grind

theorem residue_bounds (hw : 0 < w) (s : Rat) :
    0 ≤ residue w s ∧ residue w s < w := by
  have lo := Rat.mul_le_mul_of_nonneg_right (Rat.floor_le (s/w)) (Rat.le_of_lt hw)
  have hi := Rat.mul_lt_mul_of_pos_right (Rat.lt_floor_add_one (s/w)) hw
  rw [Rat.div_mul_cancel (Rat.ne_of_gt hw)] at lo hi
  rw [Rat.intCast_add, Rat.intCast_one] at hi
  unfold residue
  grind

private theorem split_at (hw : 0 < w) (q : Int) (r : Rat)
    (lo : 0 ≤ r) (hi : r < w) (eq : s = q*w + r) : residue w s = r := by
  have cancel := Rat.div_mul_cancel (a := s) (Rat.ne_of_gt hw)
  have a : q ≤ (s/w).floor := by
    rw [Rat.le_floor_iff]
    apply Rat.le_of_mul_le_mul_right _ hw
    grind
  have b : (s/w).floor < q+1 := by
    rw [Rat.floor_lt_iff, Rat.intCast_add, Rat.intCast_one, ← Rat.mul_lt_mul_right hw]
    grind
  rw [residue, show (s/w).floor = q by omega]
  grind

-- A full endpoint never creates a new fractional slot. At equality
-- with w the slot is closed and the new remainder must be exactly zero.
theorem carry (hw : 0 < w) (s : Rat) (lo : 0 ≤ x) (hi : x ≤ w) :
    let r := x + residue w s
    residue w (x+s) = if r < w then r else r-w := by
  have := residue_bounds hw s
  intro r
  split
  · next h =>
    apply split_at hw (s/w).floor r (by unfold r; grind) h
    unfold r residue
    grind
  · next h =>
    apply split_at hw ((s/w).floor + 1) (r-w) (by grind) (by unfold r; grind)
    rw [Rat.intCast_add, Rat.intCast_one]
    unfold r residue
    grind

-- Consolidating two interior movements into one, plus a possible
-- full-width step, gains 2*x*r or 2*(w-x)*(w-r) in squared error.
theorem gain (hw : 0 < w) (s : Rat) (lo : 0 ≤ x) (hi : x ≤ w) :
    peak w (x+s) - (x*x + peak w s) =
      if x + residue w s < w then 2*(x*residue w s)
      else 2*((w-x)*(w-residue w s)) := by
  simp only [peak, carry hw s lo hi]
  split <;> grind

private theorem step (hw : 0 < w) (s : Rat) (lo : 0 ≤ x) (hi : x ≤ w) :
    x*x + peak w s ≤ peak w (x+s) ∧
    (x*x + peak w s = peak w (x+s) ↔ x = 0 ∨ x = w ∨ residue w s = 0) ∧
    (x*x + peak w s = peak w (x+s) ∧ residue w (x+s) = 0 ↔
      (x = 0 ∨ x = w) ∧ residue w s = 0) := by
  obtain ⟨a, b⟩ := residue_bounds hw s
  have diff := gain hw s lo hi
  have rem := carry hw s lo hi
  dsimp only at rem
  by_cases h : x + residue w s < w
  · rw [ite_eq_left h] at diff rem
    have := Rat.mul_nonneg lo a
    have zero := Rat.mul_eq_zero (a := x) (b := residue w s)
    grind
  · rw [ite_eq_right h] at diff rem
    have := Rat.mul_nonneg (show 0 ≤ w-x by grind) (show 0 ≤ w-residue w s by grind)
    have zero := Rat.mul_eq_zero (a := w-x) (b := w-residue w s)
    grind

-- A zero remainder alone cannot certify endpoint inputs: two half
-- widths sum to a full step. Keep equality in the third invariant.
theorem concentrated (hw : 0 < w) (valid : Inside w xs) :
    squares xs ≤ peak w xs.sum ∧
    (squares xs = peak w xs.sum ↔ interior w xs ≤ 1) ∧
    (squares xs = peak w xs.sum ∧ residue w xs.sum = 0 ↔ interior w xs = 0) := by
  induction xs with
  | nil =>
    have zero := split_at (s := 0) hw 0 0 (by decide) hw (by simp; grind)
    simp [squares, peak, interior, zero]
    grind
  | cons x xs ih =>
    obtain ⟨⟨lo, hi⟩, rest⟩ := List.forall_mem_cons.mp valid
    have tail := ih rest
    have add := step hw xs.sum lo hi
    rw [show squares (x :: xs) = x*x + squares xs by simp [squares],
      List.sum_cons, show interior w (x :: xs) =
        interior w xs + if x ≠ 0 ∧ x ≠ w then 1 else 0 by simp [interior, List.countP_cons]]
    split <;> grind

-- Moving more mass away from the best endpoint strictly raises the
-- maximum, so attaining it also forces the allocation between labels.
theorem peak_increases (hw : 0 < w) (lt : x < y) : peak w x < peak w y := by
  by_cases close : y-x ≤ w
  · have inc := (step hw x (show 0 ≤ y-x by grind) close).1
    rw [show y-x+x = y by grind] at inc
    have h : 0 < y-x := by grind
    have := Rat.mul_pos h h
    grind
  · obtain ⟨a, ha⟩ := residue_bounds hw x
    obtain ⟨b, hb⟩ := residue_bounds hw y
    have := Rat.mul_nonneg a (show 0 ≤ w-residue w x by grind)
    have := Rat.mul_nonneg b b
    have := Rat.mul_lt_mul_of_pos_right (show x < y-residue w y by grind) hw
    unfold peak
    grind

def cost (base : Rat) (xs : List Rat) :=
  (xs.map fun x => (base+x)*(base+x)).sum

def lower (b : Rat) (n : Nat) (s : Rat) := n*(b+s/n)*(b+s/n)
def upper (b w : Rat) (n : Nat) (s : Rat) :=
  let r := residue w s
  n*b*b + (s-r)*(2*b+w) + r*(2*b+r)

theorem expand (b : Rat) (xs : List Rat) :
    cost b xs = xs.length*b*b + 2*b*xs.sum + squares xs := by
  induction xs with
  | nil => simp [cost, squares]; grind
  | cons x xs ih =>
    rw [show cost b (x::xs) = (b+x)*(b+x) + cost b xs by simp [cost],
      show squares (x::xs) = x*x + squares xs by simp [squares], ih,
      List.sum_cons, List.length_cons, Rat.natCast_add]
    grind

-- The lower endpoint uses the scatter of the movements. This identity
-- also holds for an empty class (zero required mass).
private theorem same_mean (b : Rat) (xs : List Rat) :
    lower b xs.length xs.sum ≤ cost b xs ∧
    (cost b xs = lower b xs.length xs.sum ↔ ∀ x ∈ xs, x = xs.sum / xs.length) := by
  have mean : xs.sum / (xs.length : Rat) * xs.length = xs.sum := by
    by_cases h : xs = []
    · subst xs; simp
    exact Rat.div_mul_cancel (by simpa using h)
  have sc := TargetEncoding.training_scatter xs
  change 0 ≤ squares xs - xs.sum*(xs.sum/xs.length) ∧
    (squares xs - xs.sum*(xs.sum/xs.length) = 0 ↔ ∀ x ∈ xs, x = xs.sum/xs.length) at sc
  have value : lower b xs.length xs.sum =
      xs.length*b*b + 2*b*xs.sum + xs.sum*(xs.sum/xs.length) := by
    let m := xs.sum/(xs.length : Rat)
    calc
      _ = xs.length*b*b + 2*b*(m*xs.length) + (m*xs.length)*m := by
        unfold lower m
        grind
      _ = _ := by unfold m; rw [mean]
  rw [expand, value]
  grind

theorem minimum (hb : 0 ≤ b) (lo : 0 ≤ s) (need : s ≤ xs.sum) :
    lower b xs.length s ≤ cost b xs ∧
    (cost b xs = lower b xs.length s ↔ xs.sum = s ∧ ∀ x ∈ xs, x = s/xs.length) := by
  have same := same_mean b xs
  by_cases eq : xs.sum = s
  · rw [eq] at same
    exact ⟨same.1, by simp only [same.2, eq, true_and]⟩
  have count : 0 < (xs.length : Rat) := by
    rw [Rat.natCast_pos, List.length_pos_iff]
    rintro rfl
    simp at need eq
    grind
  have lt : s/xs.length < xs.sum/xs.length := by
    rw [← Rat.mul_lt_mul_right count, Rat.div_mul_cancel (Rat.ne_of_gt count),
      Rat.div_mul_cancel (Rat.ne_of_gt count)]
    grind
  have a : 0 ≤ b + s/xs.length := Rat.add_nonneg hb
    (Rat.mul_nonneg lo (Rat.le_of_lt (Rat.inv_pos.mpr count)))
  have strict : lower b xs.length s < lower b xs.length xs.sum := by
    have diff := Rat.mul_pos count (Rat.mul_pos (show 0 < xs.sum/xs.length - s/xs.length by grind)
      (show 0 < b+xs.sum/xs.length + (b+s/xs.length) by grind))
    unfold lower
    grind
  grind

theorem maximum (hw : 0 < w) (hb : 0 ≤ b) (valid : Inside w xs) (limit : xs.sum ≤ s) :
    cost b xs ≤ upper b w xs.length s ∧
    (cost b xs = upper b w xs.length s ↔ xs.sum = s ∧ interior w xs ≤ 1) := by
  have formula : upper b w xs.length s = xs.length*b*b + 2*b*s + peak w s := by
    unfold upper peak
    grind
  obtain ⟨le, iff, _⟩ := concentrated hw valid
  rw [expand, formula]
  by_cases eq : xs.sum = s
  · subst s; grind
  · have := peak_increases hw (Rat.lt_of_le_of_ne limit eq)
    have := Rat.mul_le_mul_of_nonneg_left limit hb
    grind

-- Explicit witnesses, including n = 0. Sharing among equal labels
-- attains the lower bound; filling them one at a time attains the upper.
def share (n : Nat) (s : Rat) := List.replicate n (s/n)

def fill (w : Rat) : Nat → Rat → List Rat
  | 0, _ => []
  | n+1, s =>
    if s ≤ w then s :: List.replicate n 0
    else w :: fill w n (s-w)

variable {n : Nat}

private theorem total (k : Nat) (x : Rat) : (List.replicate k x).sum = k*x := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [List.replicate_succ, List.sum_cons, ih, Rat.natCast_add]
    grind

theorem shared (lo : 0 ≤ s) (hi : s ≤ n*w) :
    let xs := share n s
    xs.length = n ∧ Inside w xs ∧ xs.sum = s ∧ ∀ x ∈ xs, x = s/n := by
  rw [share]
  by_cases empty : n = 0
  · subst n
    simp [Inside] at hi ⊢
    grind
  have pos : 0 < (n : Rat) := Rat.natCast_pos.mpr (Nat.pos_of_ne_zero empty)
  have sum := Rat.div_mul_cancel (a := s) (Rat.ne_of_gt pos)
  refine ⟨List.length_replicate, fun x hx => ?_, ?_, fun _ hx => (List.mem_replicate.mp hx).2⟩
  · rw [(List.mem_replicate.mp hx).2]
    exact ⟨Rat.mul_nonneg lo (Rat.le_of_lt (Rat.inv_pos.mpr pos)),
      Rat.le_of_mul_le_mul_right (by rw [sum, Rat.mul_comm w]; exact hi) pos⟩
  · rw [total, Rat.mul_comm, sum]

theorem filled (hw : 0 < w) (lo : 0 ≤ s) (hi : s ≤ n*w) :
    let xs := fill w n s
    xs.length = n ∧ Inside w xs ∧ xs.sum = s ∧ interior w xs ≤ 1 := by
  induction n generalizing s with
  | zero =>
    simp [fill, Inside, interior] at hi ⊢
    grind
  | succ n ih =>
    rw [fill]
    split
    · next small =>
      simp [Inside, lo, small, Rat.le_of_lt hw, total, Rat.add_zero, interior,
        List.countP_cons, List.countP_replicate]
      grind
    · next large =>
      rw [Rat.natCast_add] at hi
      obtain ⟨size, valid, sum, count⟩ := ih (s := s-w) (by grind) (by grind)
      dsimp only
      rw [List.length_cons, size, List.sum_cons, sum]
      exact ⟨rfl, List.forall_mem_cons.mpr ⟨⟨Rat.le_of_lt hw, Rat.le_refl⟩, valid⟩,
        by grind, by simpa [interior, List.countP_cons] using count⟩

end BrierRange
