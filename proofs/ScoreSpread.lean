import CallbackMean
import TargetEncoding

namespace ScoreSpread

open CallbackMean RankBits

-- One candidate, in validation order. These are signed, integral
-- multiples of the smallest positive binary64, not rounded deviations.
def sums (xs : List Int) := xs.foldl
  (fun p x => (p.1 + x, p.2 + x*x)) ((0 : Int), (0 : Int))

def spread (xs : List Int) : Int :=
  xs.length * (sums xs).2 - (sums xs).1 * (sums xs).1

def variance (xs : List Rat) :=
  let m := FoldMeans.mean xs
  (xs.map fun x => (x-m)*(x-m)).sum / xs.length

def read (xs : List Int) (u : Nat) := xs.map (mkRat · u)

variable {xs ys : List Int} {u : Nat}

theorem columns (xs : List Int) :
    sums xs = (xs.sum, (xs.map fun x => x*x).sum) := by
  suffices aux : ∀ a b : Int,
      xs.foldl (fun p x => (p.1+x, p.2+x*x)) (a,b) =
        (a+xs.sum, b+(xs.map fun x => x*x).sum) by
    simpa [sums] using aux 0 0
  induction xs with
  | nil => simp
  | cons x xs ih =>
    intro a b
    rw [List.foldl_cons, ih, List.map_cons, List.sum_cons, List.sum_cons]
    simp [Int.add_assoc]

theorem permuted (p : xs.Perm ys) :
    sums xs = sums ys ∧ spread xs = spread ys := by
  have same : sums xs = sums ys := by
    apply p.foldl_eq'
    intros
    apply Prod.ext <;> dsimp <;> omega
  simp only [spread, same, p.length_eq, and_self]

theorem scaled_sums (xs : List Int) (pos : 0 < u) :
    (read xs u).sum * u = ((sums xs).1 : Rat) ∧
      ((read xs u).map (fun x => x*x)).sum * u * u = ((sums xs).2 : Rat) := by
  simp only [columns]
  induction xs with
  | nil => simp [read]
  | cons x xs ih =>
    have div : mkRat x u * u = (x : Rat) := by
      rw [Rat.mkRat_eq_div, Rat.div_mul_cancel (Rat.ne_of_gt (Rat.natCast_pos.mpr pos))]
    simp only [show read (x :: xs) u = mkRat x u :: read xs u from rfl,
      List.sum_cons, List.map_cons, Rat.intCast_add, Rat.intCast_mul]
    grind

theorem mean (xs : List Int) (pos : 0 < u) :
    mkRat (sums xs).1 (xs.length * u) = FoldMeans.mean (read xs u) := by
  rw [read, ← CallbackMean.exact pos, result, stream pos, List.length_map, columns]

-- Expanding the squared distances must use the exact center. If a
-- rounded center is substituted, even two adjacent scores can give
-- twice the true variance.
theorem centered (ys : List Rat) :
    variance ys = (TargetEncoding.moments ys).data.2 / ys.length := by
  let m := FoldMeans.mean ys
  have full (zs : List Rat) :
      (zs.map fun z => (z-m)*(z-m)).sum =
      (zs.map fun z => z*z).sum - 2*zs.sum*m + zs.length*m*m := by
    induction zs with
    | nil => simp; grind
    | cons z zs ih =>
      rw [List.map_cons, List.map_cons, List.sum_cons, List.sum_cons, List.sum_cons, ih,
        List.length_cons, Rat.natCast_add, Rat.natCast_ofNat]
      grind
  have eq : m * ys.length = ys.sum := by
    by_cases empty : ys = []
    · simp [empty]
    exact Rat.div_mul_cancel (by simpa using empty)
  change (ys.map fun z => (z-m)*(z-m)).sum / ys.length = _
  rw [full]
  change (_ : Rat) / _ = ((ys.map (fun z => z*z)).sum - ys.sum * m) / ys.length
  congr 1
  grind

theorem population (xs : List Int) (pos : 0 < u) :
    let n := (xs.length : Rat)
    (spread xs : Rat) = n * (TargetEncoding.moments (read xs u)).data.2 * u * u := by
  have eq : FoldMeans.mean (read xs u) * xs.length = (read xs u).sum := by
    by_cases empty : xs = []
    · simp [read, empty]
    rw [FoldMeans.mean, read, List.length_map]
    exact Rat.div_mul_cancel (by simpa using empty)
  obtain ⟨a,b⟩ := scaled_sums xs pos
  simp only [spread, Rat.intCast_sub, Rat.intCast_mul, Rat.intCast_natCast, ← a, ← b]
  change _ = (xs.length : Rat) *
    (((read xs u).map (fun x => x*x)).sum - (read xs u).sum * FoldMeans.mean (read xs u)) * u * u
  grind

theorem normalized (xs : List Int) (pos : 0 < u) :
    mkRat (spread xs) ((xs.length * u)^2) = variance (read xs u) := by
  by_cases empty : xs = []
  · simp [empty, spread, sums, read, variance, Rat.div_def]
  have n := Rat.natCast_pos.mpr (List.length_pos_iff.mpr empty)
  have unit := Rat.natCast_pos.mpr pos
  have := Rat.mul_inv_cancel _ (Rat.ne_of_gt n)
  have := Rat.mul_inv_cancel _ (Rat.ne_of_gt unit)
  rw [Rat.mkRat_eq_div, population xs pos, centered, Nat.pow_two, Rat.natCast_mul, Rat.natCast_mul,
    show (read xs u).length = xs.length by simp [read]]
  simp only [Rat.div_def, Rat.inv_mul_rev]
  grind

theorem captured (words : List Bits) :
    let xs := words.map signedUnits
    mkRat (sums xs).1 (words.length * unit) = FoldMeans.mean (words.map value) ∧
    mkRat (spread xs) ((words.length * unit)^2) = variance (words.map value) := by
  unfold value
  simpa only [read, List.length_map, List.map_map, Function.comp_def] using
    And.intro (mean (words.map signedUnits) unit_pos) (normalized (words.map signedUnits) unit_pos)

theorem nonnegative (xs : List Int) : 0 ≤ spread xs := by
  have h := (TargetEncoding.training_scatter (read xs 1)).1
  rw [← Rat.intCast_nonneg, population xs (show 0 < 1 by decide)]
  simpa using Rat.mul_nonneg (Rat.natCast_nonneg (a := xs.length)) h

theorem zero (xs : List Int) (pos : 0 < u) (nonempty : xs ≠ []) :
    spread xs = 0 ↔ ∀ x ∈ read xs u, x = FoldMeans.mean (read xs u) := by
  have n := Rat.ne_of_gt (Rat.natCast_pos.mpr (List.length_pos_iff.mpr nonempty))
  have v := Rat.ne_of_gt (Rat.natCast_pos.mpr pos)
  have same := (TargetEncoding.training_scatter (read xs u)).2
  rw [← Rat.intCast_inj (b := 0), population xs pos]
  simp only [Rat.intCast_zero, Rat.mul_eq_zero, n, v, false_or, or_false]
  exact same

-- The standard deviation is no larger than the largest allowed
-- magnitude, even when subtracting the two extreme scores would overflow.
theorem bounded {limit : Nat} (valid : ∀ x ∈ xs, x*x ≤ (limit : Int)*limit) :
    (spread xs).toNat ≤ (xs.length * limit)^2 := by
  have sq : (xs.map fun x => x*x).sum ≤ (xs.length : Int) * (limit*limit : Int) := by
    induction xs with
    | nil => simp
    | cons x xs ih =>
      obtain ⟨h,t⟩ := List.forall_mem_cons.mp valid
      have := ih t
      rw [List.map_cons, List.sum_cons, List.length_cons, Int.natCast_add, Int.natCast_one,
        Int.add_mul, Int.one_mul]
      omega
  have upper := Int.mul_le_mul_of_nonneg_left sq (Int.natCast_nonneg xs.length)
  rw [Int.toNat_le, spread, columns, Nat.pow_two, Int.natCast_mul, Int.natCast_mul]
  have square : 0 ≤ xs.sum * xs.sum := by
    by_cases h : 0 ≤ xs.sum
    · exact Int.mul_nonneg h h
    have h' : 0 ≤ -xs.sum := by omega
    simpa only [Int.neg_mul_neg] using Int.mul_nonneg h' h'
  dsimp
  grind

end ScoreSpread
