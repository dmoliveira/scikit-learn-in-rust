import TargetEncoding
import Voting

namespace TargetBlend

open TargetEncoding

-- One class column, in (category mean, training mean) order. For fixed
-- smoothing the inputs may also be arbitrary continuous targets.
abbrev Column := Rat × Rat
def blend (a b : Rat) (z : Column) := (z.1*a + z.2*b) / (a+b)
def variance (p : Rat) := p*(1-p)
def adaptive (n : Rat) (z : Column) :=
  if variance z.2 = 0 then z.2 else blend (n * variance z.2) (variance z.1) z

variable {a b n total : Rat} {z : Column}

-- In exact arithmetic the two shares are complementary. Computing one
-- from the rounded other share can erase the entire prior contribution.
theorem shares (z : Column) (pos : 0 < a+b) :
    blend a b z = z.1 * (a/(a+b)) + z.2 * (1-a/(a+b)) := by
  have := Rat.mul_inv_cancel _ (Rat.ne_of_gt pos)
  simp only [blend, Rat.div_def]
  grind

theorem prior_only (p : Rat) (mass : 0 < a) (smoothing : 0 < b) (pos : 0 < p) :
    0 < blend a b (0, p) := by
  simp only [blend, Rat.zero_mul, Rat.zero_add]
  exact Rat.mul_pos (Rat.mul_pos pos smoothing) (Rat.inv_pos.mpr (by grind))

theorem blend_bounds (z : Column) (ha : 0 < a) (hb : 0 ≤ b) :
    min z.1 z.2 ≤ blend a b z ∧ blend a b z ≤ max z.1 z.2 := by
  have pos : 0 < a+b := by grind
  obtain ⟨y, value, lo, hi⟩ := Voting.voting_bounds [(z.1,a), (z.2,b)]
    (min z.1 z.2) (max z.1 z.2) (by simpa [Voting.total, Rat.add_zero] using pos)
    (by simp [Rat.le_of_lt ha, hb]; grind)
  have same : blend a b z = y := by
    simpa [Voting.average, Voting.total, Voting.numerator, Rat.add_zero, Rat.ne_of_gt pos,
      blend] using value
  rw [same]
  exact ⟨lo, hi⟩

theorem common_scale (z : Column) (a b scale : Rat) (nz : scale ≠ 0) :
    blend (a*scale) (b*scale) z = blend a b z := by
  have := Rat.mul_inv_cancel _ nz
  unfold blend
  rw [← Rat.add_mul, Rat.div_def, Rat.div_def, Rat.inv_mul_rev]
  grind

theorem cleared_counts (z : Column) (scatter withinClass : Rat)
    (hn : 0 < n) (ht : 0 < total) :
    blend (scatter*n*n) (withinClass*total) z =
      blend (scatter/total) (withinClass/n/n) z := by
  have nn := Rat.ne_of_gt hn
  have nt := Rat.ne_of_gt ht
  have eq := common_scale z (scatter/total) (withinClass/n/n) (total*n*n)
    (by simp [Rat.mul_eq_zero, nn, nt])
  have left : scatter/total * (total*n*n) = scatter*n*n := by
    rw [← Rat.mul_assoc, ← Rat.mul_assoc, Rat.div_mul_cancel nt]
  have right : withinClass/n/n * (total*n*n) = withinClass*total := by
    rw [show total*n*n = n*n*total by grind, ← Rat.mul_assoc, ← Rat.mul_assoc,
      Rat.div_mul_cancel nn, Rat.div_mul_cancel nn]
  rwa [left, right] at eq

def Indicators (xs : List Rat) := ∀ x ∈ xs, x = 0 ∨ x = 1

theorem indicator_scatter {xs : List Rat} (binary : Indicators xs) (populated : xs ≠ []) :
    let m := (moments xs).data.1
    0 ≤ m ∧ m ≤ 1 ∧ (moments xs).data.2 = xs.length * variance m := by
  have sq : (xs.map (fun x => x*x)).sum = xs.sum := by
    suffices xs.map (fun x => x*x) = xs by rw [this]
    refine (List.map_congr_left (g := id) ?_).trans (List.map_id xs)
    intro x hx
    rcases binary x hx with rfl | rfl <;> simp
  have bounds : 0 ≤ xs.sum ∧ xs.sum ≤ (xs.length : Rat) := by
    clear populated sq
    induction xs with
    | nil => simp
    | cons x xs ih =>
      specialize ih (fun v h => binary v (List.mem_cons_of_mem x h))
      have := binary x List.mem_cons_self
      rw [List.sum_cons, List.length_cons, Rat.natCast_add, Rat.natCast_ofNat]
      grind
  have pos : 0 < (xs.length : Rat) := Rat.natCast_pos.mpr (List.length_pos_iff.mpr populated)
  have eq := Rat.div_mul_cancel (a := xs.sum) (Rat.ne_of_gt pos)
  simp only [moments, variance, sq]
  refine ⟨Rat.mul_nonneg bounds.1 (Rat.le_of_lt (Rat.inv_pos.mpr pos)), ?_, ?_⟩
  · apply Rat.le_of_mul_le_mul_right _ pos
    rw [eq, Rat.one_mul]
    exact bounds.2
  · grind

-- The actual scatter formula reduces to just the local count and two
-- frequencies. No unknown held-out label enters either variance.
theorem indicator_blend {xs ys : List Rat} (localBits : Indicators xs) (priorBits : Indicators ys)
    (group : xs ≠ []) (prior : ys ≠ []) :
    let g := moments xs
    let p := moments ys
    let pair := (g.data.1, p.data.1)
    (if p.data.2 = 0 then p.data.1
      else blend (p.data.2 / ys.length) (g.data.2 / xs.length / xs.length) pair) =
      adaptive xs.length pair := by
  intro g p pair
  have hn : (xs.length : Rat) ≠ 0 := by simpa using group
  have ht : (ys.length : Rat) ≠ 0 := by simpa using prior
  have a : g.data.2 = xs.length * variance g.data.1 := (indicator_scatter localBits group).2.2
  have b : p.data.2 = ys.length * variance p.data.1 := (indicator_scatter priorBits prior).2.2
  rw [a, b, adaptive]
  by_cases flat : variance p.data.1 = 0
  · simp [pair, flat]
  · rw [ite_eq_right (by simp [Rat.mul_eq_zero, ht, flat]), ite_eq_right flat,
      Rat.mul_comm (ys.length : Rat), Rat.mul_div_cancel ht,
      Rat.mul_comm (xs.length : Rat), Rat.mul_div_cancel hn]
    simpa only [pair, Rat.div_mul_cancel hn, Rat.mul_comm (variance p.data.1)] using
      (common_scale pair (variance p.data.1) (variance g.data.1 / xs.length) xs.length hn).symm

theorem variance_pos {p : Rat} (lo : 0 < p) (hi : p < 1) : 0 < variance p :=
  Rat.mul_pos lo (by grind)

theorem adaptive_bounds (hn : 0 < n) (x : 0 ≤ z.1 ∧ z.1 ≤ 1) (p : 0 ≤ z.2 ∧ z.2 ≤ 1) :
    min z.1 z.2 ≤ adaptive n z ∧ adaptive n z ≤ max z.1 z.2 := by
  rw [adaptive]
  split
  · grind
  next ne =>
    have a : 0 ≤ variance z.2 := Rat.mul_nonneg p.1 (by grind)
    have b : 0 ≤ variance z.1 := Rat.mul_nonneg x.1 (by grind)
    exact blend_bounds z (Rat.mul_pos hn (by grind)) b

-- A common prior count is one pair of masses for the entire block.
-- Adaptive smoothing instead chooses a different pair for every class.
def unit (zs : List Column) := (zs.map Prod.fst).sum = 1 ∧ (zs.map Prod.snd).sum = 1

theorem fixed_mass {zs : List Column} (ok : unit zs) (hn : 0 < n) (hs : 0 ≤ b) :
    (zs.map (blend n b)).sum = 1 := by
  have pos : 0 < n+b := by grind
  have eq (vs : List Column) : (vs.map (blend n b)).sum * (n+b) =
      (vs.map Prod.fst).sum * n + (vs.map Prod.snd).sum * b := by
    induction vs with
    | nil => simp [Rat.add_zero]
    | cons v vs ih =>
      have one : blend n b v * (n+b) = v.1*n + v.2*b := Rat.div_mul_cancel (Rat.ne_of_gt pos)
      simp only [List.map_cons, List.sum_cons]
      grind
  have h := eq zs
  rw [ok.1, ok.2] at h
  have := Rat.mul_inv_cancel _ (Rat.ne_of_gt pos)
  grind

theorem three_classes (n : Rat) (hn : 0 < n) :
    adaptive n (1/2, 1/3) + adaptive n (1/2, 1/3) + adaptive n (0, 1/3) =
      (8*n + 6) / (8*n + 9) := by
  have two : variance (1/3) = 2/9 := by decide +kernel
  have half : variance (1/2) = 1/4 := by decide +kernel
  have zero : variance 0 = 0 := by simp [variance]
  simp only [adaptive, two, half, zero, ite_eq_right (by grind : (2/9 : Rat) ≠ 0), blend,
    Rat.zero_mul, Rat.mul_zero, Rat.add_zero, Rat.div_def 0]
  have eq := Rat.div_mul_cancel (a := (1/2)*(n*(2/9))+(1/3)*(1/4))
    (b := n*(2/9)+1/4) (by grind)
  have inv := Rat.mul_inv_cancel (8*n+9) (by grind)
  rw [Rat.div_def (8*n+6)]
  grind

end TargetBlend
