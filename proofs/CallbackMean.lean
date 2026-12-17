import CutoffGrid
import RankBits

namespace CallbackMean

open RankBits

-- One column of aligned callback scores. The input to the reduction
-- is already rounded to binary64 (including any interpolation). Model
-- as_integer_ratio by the reduced fraction of that exact value.
def encode (u : Nat) (x : Rat) : Int := x.num * (u / x.den : Nat)
def total (u : Nat) (xs : List Rat) :=
  xs.foldl (fun acc x => acc + encode u x) (0 : Int)
def result (u : Nat) (xs : List Rat) := mkRat (total u xs) (xs.length * u)

variable {u : Nat}

theorem recover (pos : 0 < u) (n : Int) :
    (mkRat n u).den ∣ u ∧ encode u (mkRat n u) = n := by
  generalize eq : mkRat n u = x
  rcases x with ⟨a, b, ne, red⟩
  obtain ⟨k, _, num, den⟩ := Rat.mkRat_num_den (Nat.ne_of_gt pos) eq
  refine ⟨⟨k, den⟩, ?_⟩
  change a * (↑(u / b) : Int) = n
  rw [den, Nat.mul_div_cancel_left _ (Nat.pos_of_ne_zero ne), ← num]

def unit : Nat := 1 <<< 1074
theorem unit_pos : 0 < unit := by decide
def value := fun w : Bits => mkRat (signedUnits w) unit

-- The finite interpretation uses the hidden bit exactly for normals.
-- Signed zeros contribute the same number of units. No shifts of a
-- partial sum or conversion of the whole total to Float are required.
theorem binary_units (w : Bits) :
    (value w).den ∣ unit ∧ encode unit (value w) = signedUnits w :=
  recover unit_pos _

theorem zeroes : value minusZero = 0 ∧ value 0 = 0 := by
  have zeros : signedUnits minusZero = 0 ∧ signedUnits 0 = 0 := by decide
  simp only [value, zeros.1, zeros.2]
  simp

private theorem accumulate (pos : 0 < u) (xs : List Int) (acc : Int) :
    (xs.map (mkRat · u)).foldl (fun a x => a + encode u x) acc = acc + xs.sum := by
  induction xs generalizing acc with
  | nil => simp
  | cons n tail ih =>
    rw [List.map_cons, List.foldl_cons, (recover pos n).2, ih, List.sum_cons, Int.add_assoc]

theorem stream (pos : 0 < u) (xs : List Int) :
    total u (xs.map (mkRat · u)) = xs.sum := by
  rw [total, accumulate pos, Int.zero_add]

theorem merge (pos : 0 < u) (xs ys : List Int) :
    let terms := fun zs : List Int => total u (zs.map (mkRat · u))
    terms (xs ++ ys) = terms xs + terms ys := by
  simp only [stream pos, List.sum_append]

private theorem numerator (pos : 0 < u) (xs : List Int) :
    (xs.map (mkRat · u)).sum * u = (xs.sum : Rat) := by
  induction xs with
  | nil => simp
  | cons n xs ih =>
    rw [List.map_cons, List.sum_cons, Rat.add_mul, ih, Rat.mkRat_eq_div,
      Rat.div_mul_cancel (Rat.ne_of_gt (Rat.natCast_pos.mpr pos)), List.sum_cons, Rat.intCast_add]

-- Divide once, *after* cancellation. No claim is made that rounding
-- individual contributions divided by the number of folds would commute.
theorem exact (pos : 0 < u) (xs : List Int) :
    let scores := xs.map (mkRat · u)
    result u scores = FoldMeans.mean scores := by
  simp only [result, stream pos, FoldMeans.mean]
  rw [Rat.mkRat_eq_div, Rat.natCast_mul, ← numerator pos xs,
    Rat.div_def, Rat.inv_mul_rev, ← Rat.mul_assoc,
    Rat.mul_assoc _ (u : Rat), Rat.mul_inv_cancel _ (Rat.ne_of_gt (Rat.natCast_pos.mpr pos)),
    Rat.mul_one, Rat.div_def]

theorem reported (words : List Bits) :
    result unit (words.map value) = FoldMeans.mean (words.map value) := by
  unfold value
  simpa only [List.map_map, Function.comp_def] using exact unit_pos (words.map signedUnits)

theorem permuted {xs ys : List Bits} (perm : xs.Perm ys) :
    result unit (xs.map value) = result unit (ys.map value) := by
  rw [result, result, (perm.map value).length_eq]
  congr 1
  unfold total
  apply (perm.map value).foldl_eq'
  intros
  omega

theorem bounded (words : List Bits) (n : 0 < words.length) (lo hi : Rat)
    (range : ∀ w ∈ words, lo ≤ value w ∧ value w ≤ hi) :
    lo ≤ result unit (words.map value) ∧ result unit (words.map value) ≤ hi := by
  rw [reported]
  apply FoldMeans.mean_interval _ _ _ (by simpa using n)
  exact List.forall_mem_map.mpr range

-- Preserve the first winner even when the final conversion ties two
-- different exact results. Its finite score ranking is supplied by rank.
theorem cutoff (scores : Nat → List Bits) (rank : Rat → Int) (k : Nat) (pos : 0 < k) :
    let fast := fun i => rank (result unit ((scores i).map value))
    let direct := fun i => rank (FoldMeans.mean ((scores i).map value))
    let j := Selection.bestIndex fast k
    j < k ∧ ∀ i < k, direct i ≤ direct j ∧ (direct i = direct j → j ≤ i) := by
  simp only [reported]
  exact Selection.best_index _ _ pos

end CallbackMean
