import PartitionPaths

namespace RankInterpolation
open PartitionPaths

-- Linear interpolation at a supplied fractional rank. The rank may
-- already have been rounded in a conversion through a percentage.
def atRank (a b t : Rat) (wide : Bool) :=
  if t = 1/2 then (a+b)/2
  else if wide then a*(1-t) + b*t
  else if t < 1/2 then a + (b-a)*t
  else b - (b-a)*(1-t)

theorem from_either_end (a b t : Rat) (wide : Bool) :
    atRank a b t wide = a + (b-a)*t ∧ atRank a b t wide = b - (b-a)*(1-t) := by
  unfold atRank
  split
  · subst t
    have := Rat.mul_inv_cancel 2 (by decide)
    simp only [Rat.div_def]
    grind
  · split
    · rw [← weighted_cut]
      grind
    · split <;> grind

theorem rank_interval {a b t : Rat} (order : a ≤ b) (low : 0 ≤ t) (high : t ≤ 1)
    (wide : Bool) : a ≤ atRank a b t wide ∧ atRank a b t wide ≤ b := by
  have span : 0 ≤ b-a := by grind
  have := Rat.mul_nonneg span low
  have := Rat.mul_nonneg span (show 0 ≤ 1-t by grind)
  have := from_either_end a b t wide
  grind

theorem interior_rank {a b t : Rat} (order : a ≤ b) (low : 0 < t) (high : t < 1)
    (wide : Bool) :
    (atRank a b t wide = a ↔ a = b) ∧ (atRank a b t wide = b ↔ a = b) := by
  have := from_either_end a b t wide
  by_cases eq : a = b
  · grind
  have span : 0 < b-a := by grind
  have := Rat.mul_pos span low
  have := Rat.mul_pos span (show 0 < 1-t by grind)
  grind

-- Even if rounding puts an interpolated value on an endpoint, a
-- monotone final rounding that fixes both endpoints cannot leave the
-- bracket. This premise need not hold for two rounded products.
theorem rounded_bracket (round : Rat → Rat) (mono : ∀ x y, x ≤ y → round x ≤ round y)
    {a b v : Rat} (lo : round a = a) (hi : round b = b) (left : a ≤ v) (right : v ≤ b) :
    a ≤ round v ∧ round v ≤ b ∧ (a = b → round v = a) := by
  have := mono a v left
  have := mono v b right
  grind

-- Uniform grid in units of the smallest positive subnormal. Round the
-- exact half to the nearest integer, breaking an exact tie toward even.
def half (x : Int) := if x % 4 = 3 then x/2 + 1 else x/2

theorem nearest_even (x r : Int) :
    r = half x ↔ 2*r = x ∨ ((2*r = x-1 ∨ 2*r = x+1) ∧ r%2 = 0) := by
  unfold half
  split <;> omega

theorem middle_pair {a b : Int} (order : a ≤ b) :
    a ≤ half (a+b) ∧ half (a+b) ≤ b ∧
      (half (a+b) = a ↔ a = b ∨ (b = a+1 ∧ a%2 = 0)) ∧
      (half (a+b) = b ↔ a = b ∨ (b = a+1 ∧ b%2 = 0)) := by
  have := (nearest_even (a+b) _).mp rfl
  have := nearest_even (a+b) a
  have := nearest_even (a+b) b
  omega

-- Separately halving and adding loses at most one grid unit, but for
-- an odd constant reading even this moves outside the sample's range.
theorem split_halves (a b : Int) :
    half (a+b)-1 ≤ half a + half b ∧ half a + half b ≤ half (a+b)+1 ∧
      (half a + half a = half (a+a) ↔ a%2 = 0) := by
  have := (nearest_even a _).mp rfl
  have := (nearest_even b _).mp rfl
  have := (nearest_even (a+b) _).mp rfl
  have := (nearest_even (a+a) _).mp rfl
  omega

-- Exact characterization of the affected labels, even with multiple
-- different scores in the interval. Scores use a common ordered grid.
theorem changed_labels (scores : List Int) {a b : Int} (le : a ≤ b) :
    outliers scores b = outliers scores a +
      scores.countP fun x => decide (a ≤ x ∧ x < b) := by
  unfold outliers
  induction scores with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.countP_cons]
    split <;> split <;> split <;> simp_all <;> omega

theorem tie_jump (scores : List Int) (a : Int) :
    outliers scores (a+1) = outliers scores a + scores.count a := by
  rw [changed_labels scores (show a ≤ a+1 by omega), List.count_eq_countP]
  have same : (fun x : Int => decide (a ≤ x ∧ x < a+1)) = (fun x => x == a) := by
    funext x
    apply Bool.eq_iff_iff.mpr
    simp
    omega
  rw [same]

-- Recover the size of the lower tie group participating in the
-- cutoff. Crossing the lower endpoint flags that *whole* group.
theorem crossed_group {scores sorted : List Int} (perm : scores.Perm sorted)
    (order : sorted.Pairwise (· ≤ ·)) {i : Nat} (valid : i+1 < sorted.length) {cut : Int}
    (low : sorted[i]'(by omega) < cut) (high : cut ≤ sorted[i+1]) :
    let a := sorted[i]'(by omega)
    outliers scores cut = i+1 ∧
      outliers scores cut = outliers scores a + scores.count a := by
  intro a
  have h := contamination perm order cut (show i ≤ i+1 by omega) (Nat.le_refl _) valid
    (by omega) high
  have j := contamination perm order (sorted[i]+1) (show i ≤ i+1 by omega) (Nat.le_refl _)
    valid (by omega) (by omega)
  rw [← tie_jump, h.2.2 low, j.2.2 (by omega)]
  exact ⟨rfl, rfl⟩

end RankInterpolation
