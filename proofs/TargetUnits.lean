import TargetEncoding
import FoldMeans
import OutputColumns

namespace TargetUnits

-- A fixed affine target map. Use exact rationals for the arithmetic
-- given a divisor, without assuming a rational square root exists.
structure Scale where
  center : Rat
  divisor : Rat

def encode (s : Scale) (y : Rat) := (y - s.center) / s.divisor
def decode (s : Scale) (z : Rat) := z * s.divisor + s.center

variable {s t : Scale} {zs : List Rat}

theorem target_round_trip (valid : s.divisor ≠ 0) (ys : List Rat) :
    (ys.map (encode s)).map (decode s) = ys := by
  have cancel (y : Rat) : decode s (encode s y) = y := by
    rw [decode, encode, Rat.div_mul_cancel valid]
    grind
  simp [List.map_map, Function.comp_def, cancel]

-- A changed inverse can accidentally return the right answer at one
-- score. Two distinct scores distinguish the entire affine map.
theorem two_scores {a b : Rat} (different : a ≠ b)
    (first : decode s a = decode t a) (second : decode s b = decode t b) : s = t := by
  unfold decode at first second
  have product : (a-b) * (s.divisor-t.divisor) = 0 := by grind
  have equal : s.divisor = t.divisor := by
    rcases Rat.mul_eq_zero.mp product with h | h <;> grind
  cases s; cases t
  simp only at first equal
  grind

def scatter (ys : List Rat) := (TargetEncoding.moments ys).data.2

-- No test using only a constant score can certify the scale. Conversely,
-- nonzero scatter makes equality of every response a complete check.
theorem same_inverse (nonempty : zs ≠ []) :
    zs.map (decode s) = zs.map (decode t) ↔
      s = t ∨ (scatter zs = 0 ∧ decode s (FoldMeans.mean zs) = decode t (FoldMeans.mean zs)) := by
  have constant : scatter zs = 0 ↔ ∀ z ∈ zs, z = FoldMeans.mean zs :=
    (TargetEncoding.training_scatter zs).2
  rw [List.map_inj_left]
  constructor
  · intro same
    by_cases eq : s = t
    · exact .inl eq
    obtain ⟨a, ha⟩ := List.exists_mem_of_ne_nil zs nonempty
    have repeated : zs = List.replicate zs.length a := by
      refine List.eq_replicate_iff.mpr ⟨rfl, fun b hb => ?_⟩
      exact Classical.byContradiction fun diff => eq (two_scores diff (same b hb) (same a ha))
    have mean : FoldMeans.mean zs = a := by
      conv => lhs; rw [repeated]
      exact FoldMeans.repeated_mean a (List.length_pos_iff.mpr nonempty)
    exact .inr ⟨constant.mpr (by rw [mean]; exact (List.eq_replicate_iff.mp repeated).2),
      by rw [mean]; exact same a ha⟩
  · rintro (rfl | ⟨zero, atMean⟩) z hz
    · rfl
    · rwa [(constant.mp zero) z hz]

-- When a predictor returns its cache, an in-place inverse can decode
-- the same scores twice. On a varying batch it is safe only in raw units.
theorem cached_inverse (valid : s.divisor ≠ 0) (varying : scatter zs ≠ 0) :
    (zs.map (decode s)).map (decode s) = zs.map (decode s) ↔
      s.center = 0 ∧ s.divisor = 1 := by
  let twice : Scale := ⟨s.center*s.divisor + s.center, s.divisor*s.divisor⟩
  have compose : decode s ∘ decode s = decode twice := by
    funext z; simp only [Function.comp_apply, decode, twice]; grind
  have nonempty : zs ≠ [] := by
    intro h; subst zs
    exact varying ((TargetEncoding.training_scatter []).2.mpr (by simp))
  rw [List.map_map, compose, same_inverse nonempty]
  simp only [varying, false_and, or_false]
  constructor
  · intro eq
    have center : s.center*s.divisor + s.center = s.center := congrArg Scale.center eq
    have scale : s.divisor*s.divisor = s.divisor := congrArg Scale.divisor eq
    have m := Rat.mul_eq_zero.mp (show s.center*s.divisor = 0 by grind)
    have d := Rat.mul_eq_zero.mp (show s.divisor*(s.divisor-1) = 0 by grind)
    grind
  · rintro ⟨m,d⟩
    cases s
    simp only at m d
    simp [twice, m, d, Rat.zero_add]

-- For zero exact scatter the standard scaler uses one. For a varying
-- column the supplied divisor may also be one (the near-constant guard).
def fitted (choose : List Rat → Rat) (ys : List Rat) : Scale :=
  ⟨FoldMeans.mean ys, if scatter ys = 0 then 1 else choose ys⟩

def run (choose : List Rat → Rat) (predict : List Rat → List Rat) (ys : List Rat) :=
  let units := fitted choose ys
  (predict (ys.map (encode units))).map (decode units)

theorem zero_training (choose : List Rat → Rat) (ys : List Rat)
    (valid : (fitted choose ys).divisor ≠ 0) :
    ys.map (encode (fitted choose ys)) = List.replicate ys.length 0 ↔ scatter ys = 0 := by
  have constant : scatter ys = 0 ↔ ∀ z ∈ ys, z = FoldMeans.mean ys :=
    (TargetEncoding.training_scatter ys).2
  rw [List.eq_replicate_iff, List.length_map, and_iff_right rfl, constant]
  constructor
  · intro zero y hy
    have eq := zero _ (List.mem_map_of_mem (f := encode (fitted choose ys)) hy)
    have cancel : encode (fitted choose ys) y * (fitted choose ys).divisor =
        y - (fitted choose ys).center := Rat.div_mul_cancel valid
    rw [eq, Rat.zero_mul] at cancel
    change y = (fitted choose ys).center
    grind
  · intro all z hit
    obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hit
    simp [encode, fitted, all y hy, Rat.div_def, Rat.sub_self]

theorem constant_target (choose : List Rat → Rat) (predict : List Rat → List Rat)
    (c : Rat) {n rows : Nat} (positive : 0 < n)
    (zero : predict (List.replicate n 0) = List.replicate rows 0) :
    run choose predict (List.replicate n c) = List.replicate rows c := by
  have mean := FoldMeans.repeated_mean c positive
  have same : scatter (List.replicate n c) = 0 := by
    apply (TargetEncoding.training_scatter _).2.mpr
    change ∀ z ∈ List.replicate n c, z = FoldMeans.mean (List.replicate n c)
    simp [mean]
  have units : fitted choose (List.replicate n c) = ⟨c, 1⟩ := by simp [fitted, same, mean]
  simp [run, units, encode, Rat.div_def, Rat.sub_self, zero, decode, Rat.zero_add]

-- MultiOutputRegressor wraps one fit per output. The predictor includes
-- the fit on a fixed design and the response on a fixed query batch.
theorem decoded_column (choose : List Rat → Rat) (predict : List Rat → List Rat)
    (ys : List (List Rat)) {rows j : Nat} {out : List (List Rat)}
    (done : OutputColumns.assemble rows 0 (ys.map (run choose predict)) = some out)
    {target : List Rat} (hit : ys[j]? = some target) :
    let units := fitted choose target
    out.map (OutputColumns.readAt 0 j) =
      (predict (target.map (encode units))).map (decode units) :=
  OutputColumns.independent_output _ _ done hit 0

end TargetUnits
