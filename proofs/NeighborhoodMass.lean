import GaussianMass

namespace NeighborhoodMass

-- The diagonal is a row identity test. Other copies of the same feature
-- vector and label are eligible, including copies at distance zero.
def others (n i : Nat) := (List.range n).filter (· != i)

theorem off_diagonal (n i j : Nat) : j ∈ others n i ↔ j < n ∧ j ≠ i := by
  simp [others]

theorem neighbor_count {i n : Nat} (inside : i < n) :
    (others n i).Nodup ∧ (others n i).length = n-1 := by
  rw [others, ← List.nodup_range.erase_eq_filter]
  exact ⟨List.nodup_range.erase _, by
    rw [List.length_erase_of_mem (List.mem_range.mpr inside), List.length_range]⟩

def seed (i : Nat) := if i = 0 then 1 else 0

theorem first_candidate {n : Nat} (enough : 2 ≤ n) (i : Nat) :
    seed i ∈ others n i ∧ ∀ j ∈ others n i, seed i ≤ j := by
  constructor
  · rw [off_diagonal, seed]
    split <;> omega
  · intro j hj
    rw [off_diagonal] at hj
    unfold seed
    split <;> omega

-- Each output axis is a linear combination of the input features.
-- Shifting an input column by a common origin changes the public
-- coordinates but leaves every projected displacement unchanged.
abbrev AxisTerm := Rat × Rat × Rat × Rat

theorem translated_axis (terms : List AxisTerm) :
    (terms.map fun (a,x,_,c) => a*(x-c)).sum -
      (terms.map fun (a,_,y,c) => a*(y-c)).sum =
    (terms.map fun (a,x,_,_) => a*x).sum - (terms.map fun (a,_,y,_) => a*y).sum := by
  induction terms with
  | nil => rfl
  | cons t ts ih =>
    simp only [List.map_cons, List.sum_cons]
    grind

abbrev Triple := Rat × Rat × Rat

def gap (terms : List Triple) :=
  (terms.map fun (x,y,z) => y*y - z*z + 2*x*z - 2*x*y).sum

theorem squared_gap (terms : List Triple) :
    gap terms = (terms.map fun (x,y,_) => (x-y)*(x-y)).sum -
      (terms.map fun (x,_,z) => (x-z)*(x-z)).sum := by
  unfold gap
  induction terms with
  | nil => simp [Rat.sub_self]
  | cons t ts ih =>
    simp only [List.map_cons, List.sum_cons]
    grind

def nearer (d : Nat → Rat) (k j : Nat) := if d j - d k < 0 then j else k

private theorem minimum_scan (d : Nat → Rat) (js : List Nat) (k : Nat) :
    let m := js.foldl (nearer d) k
    m ∈ k :: js ∧ ∀ j ∈ k :: js, d m ≤ d j := by
  induction js generalizing k with
  | nil => simp
  | cons j js ih =>
    have step := ih (nearer d k j)
    simp only [List.foldl_cons, List.mem_cons, nearer] at *
    split <;> split at step <;> grind

def nearest (n i : Nat) (d : Nat → Rat) := (others n i).foldl (nearer d) (seed i)

theorem relative_shift {n : Nat} (enough : 2 ≤ n) (i : Nat) (d : Nat → Rat) :
    let m := nearest n i d
    m ∈ others n i ∧ ∀ j ∈ others n i, 0 ≤ d j - d m := by
  obtain ⟨member, best⟩ := minimum_scan d (others n i) (seed i)
  refine ⟨?_, ?_⟩
  · unfold nearest
    exact (List.mem_cons.mp member).elim
      (fun eq => eq.symm ▸ (first_candidate enough i).1) id
  · intro j hj
    have := best j (List.mem_cons_of_mem _ hj)
    unfold nearest
    grind

abbrev Column := Nat → Rat
def total (js : List Nat) (f : Column) := (js.map f).sum
def hits (js : List Nat) (same : Nat → Bool) := js.filter same
def misses (js : List Nat) (same : Nat → Bool) := js.filter (fun j => !(same j))
def probability (js : List Nat) (same : Nat → Bool) (w : Column) :=
  total (hits js same) w / total js w

theorem split_mass (js : List Nat) (same : Nat → Bool) (w : Column) :
    total (hits js same) w + total (misses js same) w = total js w := by
  unfold hits misses total
  induction js with
  | nil => simp [Rat.zero_add]
  | cons j js ih =>
    cases h : same j <;> simp [h, Rat.add_assoc] <;> grind

private theorem bounds {js : List Nat} {w : Column} (ok : ∀ j ∈ js, 0 ≤ w j) :
    0 ≤ total js w ∧ ∀ j ∈ js, w j ≤ total js w := by
  unfold total
  induction js with
  | nil => simp
  | cons j js ih =>
    obtain ⟨head, tail⟩ := List.forall_mem_cons.mp ok
    have := ih tail
    simp only [List.map_cons, List.sum_cons, List.forall_mem_cons]
    grind

theorem shifted_denominator {n : Nat} (enough : 2 ≤ n) (i : Nat) (d w : Column)
    (ok : ∀ j ∈ others n i, 0 ≤ w j) (peak : w (nearest n i d) = 1) :
    1 ≤ total (others n i) w := by
  rw [← peak]
  exact (bounds ok).2 _ (relative_shift enough i d).1

theorem probability_bounds {js : List Nat} {w : Column} (same : Nat → Bool)
    (ok : ∀ j ∈ js, 0 ≤ w j) (pos : 0 < total js w) :
    0 ≤ probability js same w ∧ probability js same w ≤ 1 := by
  have h := (bounds (js := hits js same) (w := w)
    (fun j hj => ok j (List.mem_filter.mp hj).1)).1
  have m := (bounds (js := misses js same) (w := w)
    (fun j hj => ok j (List.mem_filter.mp hj).1)).1
  have := split_mass js same w
  have eq : probability js same w * total js w = total (hits js same) w :=
    Rat.div_mul_cancel (Rat.ne_of_gt pos)
  constructor
  · exact Rat.not_lt.mp fun bad => by
      have := Rat.mul_lt_mul_of_pos_right bad pos
      grind
  · exact Rat.not_lt.mp fun bad => by
      have := Rat.mul_lt_mul_of_pos_right bad pos
      grind

-- A scan step has a supplied new positive reference unit and an
-- unshifted mass. The ratio of units models the running exp shift.
structure State where
  unit : Rat
  hit : Rat
  miss : Rat

def step (s : State) (u w : Rat) (same : Bool) : State :=
  ⟨u, s.hit * (s.unit/u) + (if same then w/u else 0),
       s.miss * (s.unit/u) + (if same then 0 else w/u)⟩

theorem rescale_both (s : State) {u : Rat} (pos : 0 < u) (w : Rat) (same : Bool) :
    let t := step s u w same
    t.hit * t.unit = s.hit * s.unit + (if same then w else 0) ∧
    t.miss * t.unit = s.miss * s.unit + (if same then 0 else w) := by
  have nz := Rat.ne_of_gt pos
  cases same <;> simp [step, Rat.add_mul, Rat.mul_assoc, Rat.div_mul_cancel nz, Rat.zero_mul]

theorem scan_totals (js : List Nat) (w unit : Column) (same : Nat → Bool)
    (valid : ∀ j ∈ js, 0 < unit j) (s : State) :
    let t := js.foldl (fun a j => step a (unit j) (w j) (same j)) s
    t.hit * t.unit = s.hit * s.unit + total (hits js same) w ∧
    t.miss * t.unit = s.miss * s.unit + total (misses js same) w := by
  induction js generalizing s with
  | nil => simp [hits, misses, total, Rat.add_zero]
  | cons j js ih =>
    obtain ⟨pos, tail⟩ := List.forall_mem_cons.mp valid
    have rest := ih tail (step s (unit j) (w j) (same j))
    have first := rescale_both s pos (w j) (same j)
    rw [List.foldl_cons]
    cases h : same j <;>
      simp only [hits, misses, total, List.filter_cons, h, Bool.not_false, Bool.not_true,
        Bool.false_eq_true, ↓reduceIte, List.map_cons, List.sum_cons] at first rest ⊢ <;> grind

theorem shifted_probability (js : List Nat) (w unit : Column) (same : Nat → Bool)
    (valid : ∀ j ∈ js, 0 < unit j) (pos : 0 < total js w) :
    let t := js.foldl (fun a j => step a (unit j) (w j) (same j)) ⟨0,0,0⟩
    t.hit / (t.hit + t.miss) = probability js same w := by
  intro t
  obtain ⟨a, b⟩ := scan_totals js w unit same valid ⟨0,0,0⟩
  have h : t.hit * t.unit = total (hits js same) w := by simpa [t, Rat.zero_mul, Rat.zero_add] using a
  have m : t.miss * t.unit = total (misses js same) w := by simpa [t, Rat.zero_mul, Rat.zero_add] using b
  have all : (t.hit + t.miss) * t.unit = total js w := by
    rw [Rat.add_mul, h, m, split_mass]
  have nz : t.unit ≠ 0 := by
    intro zero
    rw [zero, Rat.mul_zero] at all
    grind
  rw [probability, ← h, ← all, Rat.div_def, Rat.div_def, Rat.inv_mul_rev,
    ← Rat.mul_assoc, Rat.mul_assoc t.hit, Rat.mul_inv_cancel _ nz, Rat.mul_one]

-- For one parameter, d j is the product of a projected displacement
-- and a feature displacement. Work with the supplied weights: no step
-- below assumes a particular exponential implementation.
def moment (js : List Nat) (w d : Column) := total js (fun j => w j * d j)

def contrast (h m : List Nat) (w d : Column) :=
  total h fun j => total m fun k => w j * w k * (d j - d k)

theorem factor_contrast (h m : List Nat) (w d : Column) :
    contrast h m w d = moment h w d * total m w - moment m w d * total h w := by
  have one (j : Nat) : total m (fun k => w j * w k * (d j - d k)) =
      w j * d j * total m w - w j * moment m w d := by
    unfold moment total
    induction m with
    | nil => simp [Rat.mul_zero, Rat.sub_self]
    | cons k ks ih =>
      simp only [List.map_cons, List.sum_cons]
      grind
  unfold contrast moment total at *
  induction h with
  | nil => simp [Rat.mul_zero, Rat.zero_mul, Rat.sub_self]
  | cons j js ih =>
    simp only [List.map_cons, List.sum_cons, one]
    grind

theorem common_product (h m : List Nat) (w d : Column) (c : Rat) :
    contrast h m w (fun j => d j + c) = contrast h m w d := by
  simp only [contrast, show ∀ j k, d j + c - (d k + c) = d j - d k from by intros; grind]

theorem one_kind (js : List Nat) (w d : Column) :
    contrast js [] w d = 0 ∧ contrast [] js w d = 0 := by
  simp [factor_contrast, moment, total, Rat.mul_zero, Rat.zero_mul, Rat.sub_self]

-- The usual probability residual and the complement computed from
-- separate miss weights give the same directed coefficient.
def coefficient (js : List Nat) (same : Nat → Bool) (w : Column) (j : Nat) :=
  w j / total js w * ((if same j then 1 else 0) - probability js same w)

theorem complement (js : List Nat) (same : Nat → Bool) (w : Column)
    (pos : 0 < total js w) (j : Nat) :
    coefficient js same w j = w j *
      (if same j then total (misses js same) w else -total (hits js same) w) /
      (total js w * total js w) := by
  have unit := Rat.mul_inv_cancel _ (Rat.ne_of_gt pos)
  have split := split_mass js same w
  unfold coefficient probability
  simp only [Rat.div_def, Rat.inv_mul_rev]
  split <;> grind

private theorem split_moment (js : List Nat) (same : Nat → Bool) (w d : Column) (a b : Rat) :
    total js (fun j => w j * (if same j then a else b) * d j) =
      moment (hits js same) w d * a + moment (misses js same) w d * b := by
  unfold moment hits misses total
  induction js with
  | nil => simp [Rat.zero_mul, Rat.zero_add]
  | cons j js ih =>
    cases h : same j <;> simp only [List.filter_cons, h, Bool.not_false, Bool.not_true,
      Bool.false_eq_true, ↓reduceIte, List.map_cons, List.sum_cons] <;> grind

private theorem scale_total (js : List Nat) (w : Column) (a : Rat) :
    total js (fun j => w j * a) = total js w * a := by
  unfold total
  induction js with
  | nil => simp [Rat.zero_mul]
  | cons j js ih => simp only [List.map_cons, List.sum_cons, ih, Rat.add_mul]

theorem directed_contrast (js : List Nat) (same : Nat → Bool) (w d : Column)
    (pos : 0 < total js w) :
    moment js (coefficient js same w) d =
      contrast (hits js same) (misses js same) w d / (total js w * total js w) := by
  rw [factor_contrast, moment]
  have point (j : Nat) : coefficient js same w j * d j = w j *
      (if same j then total (misses js same) w else -total (hits js same) w) * d j *
      (total js w * total js w)⁻¹ := by
    rw [complement js same w pos, Rat.div_def]
    grind
  simp only [point]
  rw [scale_total, split_moment, Rat.div_def]
  grind

theorem row_balance (js : List Nat) (same : Nat → Bool) (w : Column) (pos : 0 < total js w) :
    total js (coefficient js same w) = 0 := by
  have result := directed_contrast js same w (fun _ => 1) pos
  simp only [factor_contrast, moment, Rat.mul_one, Rat.mul_comm (total (misses js same) w)
    (total (hits js same) w), Rat.sub_self, Rat.div_def, Rat.zero_mul] at result
  exact result

-- Given the log-weight derivative c - 2*d_j (the shift c is common),
-- the quotient-rule expression for the negative hit probability is
-- exactly twice the normalized contrast, with no c term left.
theorem quotient_contrast (js : List Nat) (same : Nat → Bool) (w d : Column) (c : Rat) :
    let dw := fun j => w j * (c - 2 * d j)
    let h := hits js same
    (total h w * total js dw - total h dw * total js w) / (total js w * total js w) =
      2 * contrast h (misses js same) w d / (total js w * total js w) := by
  intro dw h
  have diff (xs : List Nat) : total xs dw = total xs w * c - 2 * moment xs w d := by
    unfold moment total dw
    induction xs with
    | nil => simp [Rat.zero_mul, Rat.mul_zero, Rat.sub_self]
    | cons j js ih =>
      simp only [List.map_cons, List.sum_cons]
      grind
  rw [← split_mass js same dw, ← split_mass js same w, factor_contrast]
  simp only [h, diff]
  grind

private theorem add_total (js : List Nat) (a b : Column) :
    total js (fun j => a j + b j) = total js a + total js b := by
  unfold total
  induction js with
  | nil => simp [Rat.zero_add]
  | cons j js ih =>
    simp only [List.map_cons, List.sum_cons]
    grind

private theorem transpose (is js : List Nat) (f : Nat → Column) :
    total is (fun i => total js (f i)) = total js (fun j => total is (fun i => f i j)) := by
  induction is with
  | nil =>
    simp only [total, List.map_nil, List.sum_nil]
    induction js with
    | nil => rfl
    | cons j js ih => rw [List.map_cons, List.sum_cons, Rat.zero_add, ← ih]
  | cons i is ih =>
    have cons (a : Column) : total (i :: is) a = a i + total is a := by
      simp only [total, List.map_cons, List.sum_cons]
    simp only [cons, ih]
    rw [add_total]

-- q i j and q j i can differ. Forming a symmetric embedding gradient
-- and multiplying by X recovers the full directed sum, one cell at a
-- time. Diagonal coefficients are immaterial to this identity.
theorem symmetric_gradient (ids : List Nat) (x z : Column) (q : Nat → Column) :
    total ids (fun i => total ids (fun j => 2 * (q i j + q j i) * (z i - z j)) * x i) =
    total ids (fun i => total ids (fun j => 2 * q i j * (z i - z j) * (x i - x j))) := by
  let part := fun i j => 2 * q i j * (z i - z j) * x i
  let back := fun i j => 2 * q j i * (z i - z j) * x i
  have one (i : Nat) :
      total ids (fun j => 2 * (q i j + q j i) * (z i - z j)) * x i =
        total ids (part i) + total ids (back i) := by
    rw [← scale_total, ← add_total]
    congr 1
    funext j
    unfold part back
    grind
  have two (i : Nat) : total ids (fun j => 2 * q i j * (z i - z j) * (x i - x j)) =
      total ids (part i) + total ids (fun j => back j i) := by
    rw [← add_total]
    congr 1
    funext j
    unfold part back
    grind
  simp only [one, two, add_total]
  rw [transpose ids ids back]

end NeighborhoodMass
